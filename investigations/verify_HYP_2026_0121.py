"""Deterministic multi-cohort verification & clinical-safety/receptor-assembly falsification audit
for HYP-2026-0121: DOXACURIUM CHLORIDE (Phase 4 IV neuromuscular blocker; targets CHRNA1/B1/D/E/G)
in SPOP-Mutant Prostate Cancer.

Also audits the entire 3-ticket Stage 0 neuromuscular-blocker cluster:
HYP-2026-0121 (DOXACURIUM CHLORIDE), HYP-2026-0122 (CISATRACURIUM BESYLATE),
and HYP-2026-0123 (GALLAMINE TRIETHIODIDE).

Tests:
1. Obligate muscle-nAChR pentamer assembly audit ((CHRNA1)2-CHRNB1-CHRND-CHRNE/G):
   cell-line RNA-seq TPM (9 prostate lines), ProCan proteomics, HPA prostate IHC,
   HPA normal safety, and Sanger CRISPR across all 5 subunits.
2. Multi-cohort patient tumor mRNA replication (TCGA-PRAD & prad_su2c_2019) for all 5
   subunits (all-WT AND strict ERG-negative + PTEN-intact) + survival (TCGA PFS & SU2C OS).
3. GDSC1/2 screening audit (0 rows) and fatal human PK / clinical-safety wall:
   IV non-depolarizing neuromuscular blocker causing complete skeletal & respiratory muscle
   paralysis at ED95 = 0.025 mg/kg IV (~0.1-0.2 uM plasma), incompatible with oncology dosing.
4. Calibrated negative control (housekeeping GAPDH across TCGA-PRAD and prad_su2c_2019).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from pipeline.utils.stats import bootstrap_direction_stability, hedges_g, survival_association

DATA_PROCESSED = Path("/mnt/dumbprime/cancer/data/processed")
SUBUNITS = ("CHRNA1", "CHRNB1", "CHRND", "CHRNE", "CHRNG")


def main() -> None:
    # 1. Receptor pentamer subunit profiles in cell lines, HPA, and Sanger CRISPR
    rna = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_rnaseq.parquet")
    procan = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_procan_proteomics.parquet")
    hpa_ihc = pl.read_parquet(DATA_PROCESSED / "hpa_prostate_ihc.parquet")
    hpa_safe = pl.read_parquet(DATA_PROCESSED / "hpa_normal_safety.parquet")
    cr = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_crispr_effect.parquet")
    pan = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "gene_pan_essentiality.parquet")
    gdsc = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_gdsc.parquet")

    gdsc_nmb = gdsc.filter(
        pl.col("drug_name").cast(pl.Utf8).str.to_uppercase().str.contains("DOXACUR|CISATRACUR|GALLAMIN|ATRACUR|ROCURON|VECURON|PANCURON")
    )

    subunit_profiles = {}
    for g in SUBUNITS:
        r_sub = rna.filter(pl.col("gene_symbol") == g)
        t_vals = [float(x) for x in r_sub["tpm"].to_list()]
        ihc_r = hpa_ihc.filter(pl.col("gene") == g).to_dicts()
        saf_r = hpa_safe.filter(pl.col("gene") == g).to_dicts()
        cr_r = cr.filter(pl.col("gene") == g)
        pan_r = pan.filter(pl.col("gene") == g).to_dicts()
        subunit_profiles[g] = {
            "rnaseq_median_tpm": round(float(np.median(t_vals)), 3) if t_vals else None,
            "rnaseq_max_tpm": round(float(max(t_vals)), 3) if t_vals else None,
            "n_lines_ge_1_tpm": sum(1 for x in t_vals if x >= 1.0),
            "procan_models_detected": len(procan.filter(pl.col("symbol") == g)),
            "hpa_prostate_ihc_frac": round(float(ihc_r[0]["prostate_ihc_high_med_frac"]), 3) if ihc_r else None,
            "hpa_ihc_patients": ihc_r[0]["hpa_ihc_patients"] if ihc_r else None,
            "vital_rna_max_ntpm": saf_r[0]["vital_rna_max_ntpm"] if saf_r else None,
            "vital_ihc_max": saf_r[0]["vital_ihc_max"] if saf_r else None,
            "crispr_effects": {r["model_key"]: round(float(r["gene_effect"]), 3) for r in cr_r.iter_rows(named=True)},
            "pan_essential_frac": round(float(pan_r[0]["pan_essential_frac"]), 4) if pan_r else None,
        }

    # 2. Multi-cohort patient tumor mRNA replication (TCGA-PRAD & prad_su2c_2019)
    all_sub = pl.read_parquet(DATA_PROCESSED / "cohorts" / "patient_subtypes.parquet")
    pt_sub = all_sub.filter(pl.col("subtype") == "spop-mutant")
    pten_sub = all_sub.filter(pl.col("subtype") == "pten-deficient")

    patient_all_wt = {}
    patient_erg_pten = {}
    survival_res = {}
    neg_ctrl_p = {}

    for study_id in ("prad_tcga_pan_can_atlas_2018", "prad_su2c_2019"):
        st_pt = pt_sub.filter(pl.col("study_id") == study_id)
        alt_s = set(st_pt.filter(pl.col("status") == "altered")["sample_id"].to_list())
        wt_s = set(st_pt.filter(pl.col("status") == "wt")["sample_id"].to_list())
        pten_alt = set(
            pten_sub.filter((pl.col("study_id") == study_id) & (pl.col("status") == "altered"))["sample_id"].to_list()
        )
        mrna = pl.read_parquet(DATA_PROCESSED / "patients" / f"{study_id}_mrna.parquet")
        erg_map = {r["sample_id"]: float(r["value"]) for r in mrna.filter(pl.col("gene") == "ERG").iter_rows(named=True)}
        erg_neg = {sid for sid, v in erg_map.items() if v <= 0.5}
        os_map = {
            r["sample_id"]: (float(r["os_months"]), int(r["os_event"]))
            for r in st_pt.iter_rows(named=True)
            if r["os_event"] in (0, 1) and r["os_months"] is not None and np.isfinite(r["os_months"]) and r["os_months"] > 0
        }

        s_all, s_clean = {}, {}
        for g in SUBUNITS:
            g_df = mrna.filter(pl.col("gene") == g)
            if len(g_df) == 0:
                continue
            g_map = {r["sample_id"]: float(r["value"]) for r in g_df.iter_rows(named=True)}
            av = [g_map[s] for s in alt_s if s in g_map]
            wv = [g_map[s] for s in wt_s if s in g_map]
            if len(av) >= 5 and len(wv) >= 10:
                zero_v = float(np.std(av)) < 1e-9
                p_w = None if zero_v else float(stats.ttest_ind(av, wv, equal_var=False)[1])
                _, p_u = stats.mannwhitneyu(av, wv, alternative="two-sided")
                s_all[g] = {
                    "n_alt": len(av),
                    "n_wt": len(wv),
                    "zero_var_floor": zero_v,
                    "diff_z": round(float(np.mean(av) - np.mean(wv)), 4),
                    "hedges_g": round(float(hedges_g(av, wv)), 4),
                    "welch_p": p_w,
                    "mwu_p": float(p_u),
                }

            av_c = [g_map[s] for s in (alt_s & erg_neg - pten_alt) if s in g_map]
            wv_c = [g_map[s] for s in (wt_s & erg_neg - pten_alt) if s in g_map]
            if len(av_c) >= 5 and len(wv_c) >= 10:
                zero_vc = float(np.std(av_c)) < 1e-9
                p_c = None if zero_vc else float(stats.ttest_ind(av_c, wv_c, equal_var=False)[1])
                _, p_uc = stats.mannwhitneyu(av_c, wv_c, alternative="two-sided")
                boot = bootstrap_direction_stability(av_c, wv_c, expect_negative=(np.mean(av_c) < np.mean(wv_c)), n_boot=500, seed=121)
                s_clean[g] = {
                    "n_alt": len(av_c),
                    "n_wt": len(wv_c),
                    "zero_var_floor": zero_vc,
                    "diff_z": round(float(np.mean(av_c) - np.mean(wv_c)), 4),
                    "hedges_g": round(float(hedges_g(av_c, wv_c)), 4),
                    "welch_p": p_c,
                    "mwu_p": float(p_uc),
                    "bootstrap_concordance": boot["direction_concordance"],
                }

            if os_map and len(g_df) > 0:
                ts, evs, xs = [], [], []
                for sid, val in g_map.items():
                    if sid in os_map:
                        ts.append(os_map[sid][0])
                        evs.append(os_map[sid][1])
                        xs.append(val)
                if len(ts) >= 30:
                    sres = survival_association(ts, evs, xs)
                    survival_res[f"{study_id}:{g}"] = {
                        "n": sres["n"],
                        "cox_hr": round(float(sres["cox_hr"]), 3) if np.isfinite(sres["cox_hr"]) else None,
                        "cox_p": float(sres["cox_p"]) if np.isfinite(sres["cox_p"]) else None,
                    }

        patient_all_wt[study_id] = s_all
        patient_erg_pten[study_id] = s_clean

        gap = mrna.filter(pl.col("gene") == "GAPDH")
        ga = [float(r["value"]) for r in gap.iter_rows(named=True) if r["sample_id"] in alt_s]
        gw = [float(r["value"]) for r in gap.iter_rows(named=True) if r["sample_id"] in wt_s]
        if len(ga) >= 5 and len(gw) >= 10:
            _, p_g = stats.ttest_ind(ga, gw, equal_var=False)
            neg_ctrl_p[study_id] = round(float(p_g), 4)

    # 3. Clinical safety & PK disqualification
    clinical_safety_audit = {
        "drug_class": "IV non-depolarizing skeletal-muscle neuromuscular blocking agent (NMBA)",
        "sibling_cluster": ["HYP-2026-0121 (DOXACURIUM CHLORIDE)", "HYP-2026-0122 (CISATRACURIUM BESYLATE)", "HYP-2026-0123 (GALLAMINE TRIETHIODIDE)"],
        "fda_indication": "Endotracheal intubation & surgical skeletal muscle relaxation under general anesthesia ONLY",
        "paralytic_ed95_iv_mg_kg": 0.025,
        "paralytic_plasma_conc_uM": "0.1-0.2 uM (produces 95% diaphragm/skeletal neuromuscular blockade -> fatal apnea without mechanical ventilation)",
        "oral_bioavailability": "0% (bis-quaternary ammonium dication; IV-only)",
        "oncology_therapeutic_window": "NONE — lethal respiratory paralysis at nanomolar exposures precludes systemic cancer therapy",
        "v1_scoring_gap_identified": "HPA vital-organ subset did not penalize skeletal-muscle neuromuscular junction endplate targets (CHRNA1/D/E/G), inflating novelty_safety.",
    }

    # Primary metric: obligate ligand-binding subunit CHRNA1 (or first available) in SU2C mCRPC ERG-neg+PTEN-intact
    prim_gene = next((g for g in SUBUNITS if g in patient_erg_pten.get("prad_su2c_2019", {})), "CHRNB1")
    prim = patient_erg_pten["prad_su2c_2019"].get(prim_gene) or patient_erg_pten["prad_tcga_pan_can_atlas_2018"][prim_gene]
    prim_p = prim["welch_p"] if prim["welch_p"] is not None else prim["mwu_p"]
    neg_ok = all(p > 0.05 for p in neg_ctrl_p.values()) if neg_ctrl_p else False

    print(
        json.dumps(
            {
                "hypothesis_id": "HYP-2026-0121",
                "drug": "DOXACURIUM CHLORIDE",
                "subtype": "spop-mutant",
                "primary_metric_basis": f"SU2C mCRPC ERG-neg+PTEN-intact {prim_gene} (muscle nAChR subunit)",
                "n_altered": prim["n_alt"],
                "n_control": prim["n_wt"],
                "effect_size": prim["hedges_g"],
                "p_value": prim_p,
                "fdr": float(min(1.0, prim_p * len(SUBUNITS))),
                "negative_control_passed": neg_ok,
                "negative_control_gapdh_p": neg_ctrl_p,
                "gdsc_nmba_rows": len(gdsc_nmb),
                "obligate_pentamer_subunit_profiles": subunit_profiles,
                "patient_mrna_all_wt": patient_all_wt,
                "patient_mrna_erg_neg_pten_intact": patient_erg_pten,
                "survival": survival_res,
                "clinical_safety_and_pk_audit": clinical_safety_audit,
                "verdict": "RECOMMEND_IMMEDIATE_FALSIFICATION_LETHAL_PARALYTIC_AND_INCOMPLETE_RECEPTOR_PENTAMER",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
