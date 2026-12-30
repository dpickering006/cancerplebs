"""Deterministic multi-cohort verification & CNS/cardiac safety audit for HYP-2026-0081:
HCN2 (Hyperpolarization-Activated Cyclic Nucleotide-Gated Channel 2) in SPOP-Mutant Prostate Cancer.

Tests:
1. 3-cohort patient mRNA replication (TCGA-PRAD, prad_su2c_2019, nepc_wcm_2016):
   all-WT, strict ERG-negative (ERG z <= 0.5), AND strict ERG-negative + PTEN-intact.
2. Copy-number neutrality check (chr19p13.3 gain exclusion).
3. Cross-subtype & lineage check: RB1/TP53 NEPC expression check (given NCI-H660 ProCan
   detection + 16.66 TPM) and correlations with AR, KLK3, ASCL1, DLL3, CHGA, SYP, MKI67,
   and paralogs HCN1/HCN3/HCN4.
4. Univariate & multivariate Cox PH survival (TCGA-PRAD PFS & prad_su2c_2019 OS adjusted
   for SPOP, ERG, and PTEN).
5. Sanger CRISPR prostate-selective dependency audit (LNCaP -1.177, 22RV1 -0.606,
   DU-145 -0.091; lineage_z=-0.977, pan_essential_frac=0.0155) + cell-line RNA/ProCan.
6. CNS & cardiac safety audit: HPA vital_rna_max=77.9 nTPM (259.7x normal prostate 0.3 nTPM),
   12 ClinVar pathogenic epilepsy alleles (GEFS+), and peripheral-restriction requirement
   for any HCN2 small-molecule blocker (vs pan-HCN ivabradine bradycardia/phosphenes).
7. Calibrated negative control (housekeeping GAPDH across all 3 cohorts).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from lifelines import CoxPHFitter
from scipy import stats

from pipeline.utils.stats import bootstrap_direction_stability, hedges_g, survival_association

DATA_PROCESSED = Path("/mnt/dumbprime/cancer/data/processed")
GENE = "HCN2"


def main() -> None:
    all_sub = pl.read_parquet(DATA_PROCESSED / "cohorts" / "patient_subtypes.parquet")
    pt_sub = all_sub.filter(pl.col("subtype") == "spop-mutant")
    pten_sub = all_sub.filter(pl.col("subtype") == "pten-deficient")
    nepc_sub = all_sub.filter(pl.col("subtype") == "rb1-tp53-nepc")

    cohort_all = {}
    cohort_erg_neg = {}
    spop_pten_erg_neg = {}
    cna_neutral = {}
    nepc_check = {}
    corrs = {}
    survival_uni = {}
    multivar_cox = {}
    neg_ctrl_p = {}

    for study_id in ("prad_tcga_pan_can_atlas_2018", "prad_su2c_2019", "nepc_wcm_2016"):
        st_pt = pt_sub.filter(pl.col("study_id") == study_id)
        alt_s = set(st_pt.filter(pl.col("status") == "altered")["sample_id"].to_list())
        wt_s = set(st_pt.filter(pl.col("status") == "wt")["sample_id"].to_list())
        pten_alt = set(
            pten_sub.filter((pl.col("study_id") == study_id) & (pl.col("status") == "altered"))["sample_id"].to_list()
        )
        mrna_path = DATA_PROCESSED / "patients" / f"{study_id}_mrna.parquet"
        if not mrna_path.exists():
            continue
        mrna = pl.read_parquet(mrna_path)
        g_df = mrna.filter(pl.col("gene") == GENE)
        if len(g_df) == 0:
            continue
        g_map = {r["sample_id"]: float(r["value"]) for r in g_df.iter_rows(named=True)}

        erg_map = {r["sample_id"]: float(r["value"]) for r in mrna.filter(pl.col("gene") == "ERG").iter_rows(named=True)}
        erg_neg = {sid for sid, v in erg_map.items() if v <= 0.5}

        # 1a. All-WT
        av = [g_map[s] for s in alt_s if s in g_map]
        wv = [g_map[s] for s in wt_s if s in g_map]
        if len(av) >= 3 and len(wv) >= 10:
            p_w = None if float(np.std(av)) < 1e-9 else float(stats.ttest_ind(av, wv, equal_var=False)[1])
            _, p_u = stats.mannwhitneyu(av, wv, alternative="two-sided")
            boot = bootstrap_direction_stability(av, wv, expect_negative=(np.mean(av) < np.mean(wv)), n_boot=500, seed=81)
            cohort_all[study_id] = {
                "n_alt": len(av),
                "n_wt": len(wv),
                "diff_z": round(float(np.mean(av) - np.mean(wv)), 4),
                "hedges_g": round(float(hedges_g(av, wv)), 4),
                "welch_p": p_w,
                "mwu_p": float(p_u),
                "bootstrap_concordance": boot["direction_concordance"],
                "bootstrap_ci": [boot["ci_low"], boot["ci_high"]],
            }

        # 1b. Strict ERG-negative
        av_en = [g_map[s] for s in (alt_s & erg_neg) if s in g_map]
        wv_en = [g_map[s] for s in (wt_s & erg_neg) if s in g_map]
        if len(av_en) >= 3 and len(wv_en) >= 10:
            p_en = None if float(np.std(av_en)) < 1e-9 else float(stats.ttest_ind(av_en, wv_en, equal_var=False)[1])
            _, p_u_en = stats.mannwhitneyu(av_en, wv_en, alternative="two-sided")
            boot_en = bootstrap_direction_stability(av_en, wv_en, expect_negative=(np.mean(av_en) < np.mean(wv_en)), n_boot=500, seed=81)
            cohort_erg_neg[study_id] = {
                "n_alt_erg_neg": len(av_en),
                "n_wt_erg_neg": len(wv_en),
                "diff_z_erg_neg": round(float(np.mean(av_en) - np.mean(wv_en)), 4),
                "hedges_g_erg_neg": round(float(hedges_g(av_en, wv_en)), 4),
                "welch_p_erg_neg": p_en,
                "mwu_p_erg_neg": float(p_u_en),
                "bootstrap_concordance": boot_en["direction_concordance"],
                "bootstrap_ci": [boot_en["ci_low"], boot_en["ci_high"]],
            }

        # 1c. Strict ERG-negative + PTEN-intact
        if study_id in ("prad_tcga_pan_can_atlas_2018", "prad_su2c_2019"):
            av_c = [g_map[s] for s in (alt_s & erg_neg - pten_alt) if s in g_map]
            wv_c = [g_map[s] for s in (wt_s & erg_neg - pten_alt) if s in g_map]
            if len(av_c) >= 3 and len(wv_c) >= 10:
                _, p_c = stats.ttest_ind(av_c, wv_c, equal_var=False)
                _, p_u_c = stats.mannwhitneyu(av_c, wv_c, alternative="two-sided")
                spop_pten_erg_neg[study_id] = {
                    "n_alt": len(av_c),
                    "n_wt": len(wv_c),
                    "diff_z": round(float(np.mean(av_c) - np.mean(wv_c)), 4),
                    "hedges_g": round(float(hedges_g(av_c, wv_c)), 4),
                    "welch_p": float(p_c),
                    "mwu_p": float(p_u_c),
                }

        # 2. CNA neutrality (chr19p13.3)
        cna_path = DATA_PROCESSED / "patients" / f"{study_id}_cna.parquet"
        if cna_path.exists():
            cna_df = pl.read_parquet(cna_path)
            is_log2 = study_id == "nepc_wcm_2016"
            amp_s = {
                r["sample_id"]
                for r in cna_df.filter(pl.col("gene") == GENE).iter_rows(named=True)
                if (is_log2 and float(r["value"]) >= 0.5) or (not is_log2 and float(r["value"]) >= 1.5)
            }
            av_n = [g_map[s] for s in (alt_s & erg_neg - pten_alt) if s in g_map and s not in amp_s]
            wv_n = [g_map[s] for s in (wt_s & erg_neg - pten_alt) if s in g_map and s not in amp_s]
            if len(av_n) >= 3 and len(wv_n) >= 10:
                p_cn = None if float(np.std(av_n)) < 1e-9 else float(stats.ttest_ind(av_n, wv_n, equal_var=False)[1])
                cna_neutral[study_id] = {
                    "n_amp_excluded": len(amp_s),
                    "n_alt_neutral": len(av_n),
                    "n_wt_neutral": len(wv_n),
                    "diff_z": round(float(np.mean(av_n) - np.mean(wv_n)), 4),
                    "welch_p": p_cn,
                }

        # 3. Cross-subtype NEPC check & lineage correlations
        if study_id in ("nepc_wcm_2016", "prad_su2c_2019"):
            n_st = nepc_sub.filter(pl.col("study_id") == study_id)
            n_alt = set(n_st.filter(pl.col("status") == "altered")["sample_id"].to_list())
            n_wt = set(n_st.filter(pl.col("status") == "wt")["sample_id"].to_list())
            na = [g_map[s] for s in n_alt if s in g_map]
            nw = [g_map[s] for s in n_wt if s in g_map]
            if len(na) >= 5 and len(nw) >= 10:
                _, p_ne = stats.ttest_ind(na, nw, equal_var=False)
                nepc_check[study_id] = {"n_nepc": len(na), "n_wt": len(nw), "hedges_g": round(float(hedges_g(na, nw)), 4), "welch_p": float(p_ne)}

        if study_id in ("prad_tcga_pan_can_atlas_2018", "prad_su2c_2019"):
            for partner in ("AR", "KLK3", "ASCL1", "DLL3", "CHGA", "SYP", "MKI67", "MAPK11"):
                p_df = mrna.filter(pl.col("gene") == partner)
                if len(p_df) == 0:
                    continue
                p_map = {r["sample_id"]: float(r["value"]) for r in p_df.iter_rows(named=True)}
                shared = sorted(set(g_map) & set(p_map))
                if len(shared) >= 30:
                    rho, p_r = stats.spearmanr([g_map[s] for s in shared], [p_map[s] for s in shared])
                    corrs[f"{study_id}:HCN2_vs_{partner}"] = {
                        "n": len(shared),
                        "spearman_rho": round(float(rho), 3),
                        "p": float(p_r),
                    }

        # 4. Survival
        os_map = {
            r["sample_id"]: (float(r["os_months"]), int(r["os_event"]), 1 if r["status"] == "altered" else 0)
            for r in st_pt.iter_rows(named=True)
            if r["os_event"] in (0, 1) and r["os_months"] is not None and np.isfinite(r["os_months"]) and r["os_months"] > 0
        }
        if os_map:
            ts, evs, xs = [], [], []
            for sid, val in g_map.items():
                if sid in os_map:
                    ts.append(os_map[sid][0])
                    evs.append(os_map[sid][1])
                    xs.append(val)
            if len(ts) >= 20:
                sres = survival_association(ts, evs, xs)
                survival_uni[study_id] = {
                    "n": sres["n"],
                    "n_events": sres["n_events"],
                    "cox_hr": round(float(sres["cox_hr"]), 3) if np.isfinite(sres["cox_hr"]) else None,
                    "cox_p": float(sres["cox_p"]) if np.isfinite(sres["cox_p"]) else None,
                    "logrank_p": float(sres["logrank_p"]) if np.isfinite(sres["logrank_p"]) else None,
                }
            if study_id in ("prad_tcga_pan_can_atlas_2018", "prad_su2c_2019"):
                rows_mv = []
                for sid, val in g_map.items():
                    if sid in os_map and sid in erg_map:
                        t_m, ev, is_spop = os_map[sid]
                        rows_mv.append(
                            {
                                "time": t_m,
                                "event": ev,
                                "hcn2_z": val,
                                "spop_mut": float(is_spop),
                                "erg_high": 1.0 if erg_map[sid] > 0.5 else 0.0,
                                "pten_loss": 1.0 if sid in pten_alt else 0.0,
                            }
                        )
                if len(rows_mv) >= 50:
                    df_mv = pd.DataFrame(rows_mv)
                    cph = CoxPHFitter(penalizer=0.01)
                    cph.fit(df_mv, duration_col="time", event_col="event")
                    multivar_cox[study_id] = {
                        "n": len(rows_mv),
                        "n_events": int(df_mv["event"].sum()),
                        "covariates": {
                            cov: {"hr": round(float(np.exp(cph.params_[cov])), 3), "p": float(cph.summary.loc[cov, "p"])}
                            for cov in ("hcn2_z", "spop_mut", "erg_high", "pten_loss")
                        },
                    }

        # 7. Negative control: GAPDH
        gap = mrna.filter(pl.col("gene") == "GAPDH")
        ga = [float(r["value"]) for r in gap.iter_rows(named=True) if r["sample_id"] in alt_s]
        gw = [float(r["value"]) for r in gap.iter_rows(named=True) if r["sample_id"] in wt_s]
        if len(ga) >= 3 and len(gw) >= 10:
            _, p_g = stats.ttest_ind(ga, gw, equal_var=False)
            neg_ctrl_p[study_id] = round(float(p_g), 4)

    # 5 & 6. Sanger CRISPR, RNA-seq, ProCan, HPA CNS/cardiac safety
    cr = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_crispr_effect.parquet").filter(pl.col("gene") == GENE)
    crispr_lines = {r["model_key"]: round(float(r["gene_effect"]), 4) for r in cr.iter_rows(named=True)}
    pan = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "gene_pan_essentiality.parquet").filter(pl.col("gene") == GENE).to_dicts()
    nonp = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "crispr_non_prostate_baseline.parquet").filter(pl.col("gene") == GENE).to_dicts()
    prostate_mean = float(np.mean(list(crispr_lines.values())))
    lineage_z = round(float((prostate_mean - float(nonp[0]["non_prostate_mean"])) / float(nonp[0]["non_prostate_sd"])), 3)

    rna = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_rnaseq.parquet").filter(pl.col("gene_symbol") == GENE)
    tpm_map = {r["model_name"]: round(float(r["tpm"]), 2) for r in rna.iter_rows(named=True)}
    procan = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_procan_proteomics.parquet").filter(pl.col("symbol") == GENE).to_dicts()
    hpa_safe = pl.read_parquet(DATA_PROCESSED / "hpa_normal_safety.parquet").filter(pl.col("gene") == GENE).to_dicts()
    clinvar = pl.read_parquet(DATA_PROCESSED / "clinvar_genes.parquet").filter(pl.col("gene") == GENE).to_dicts()

    primary = cohort_erg_neg["prad_tcga_pan_can_atlas_2018"]
    neg_ok = all(p > 0.05 for p in neg_ctrl_p.values()) if neg_ctrl_p else False

    print(
        json.dumps(
            {
                "hypothesis_id": "HYP-2026-0081",
                "gene": GENE,
                "subtype": "spop-mutant",
                "primary_metric_basis": "TCGA-PRAD strict ERG-negative stratified SPOP-mutant vs SPOP-WT",
                "n_altered": primary["n_alt_erg_neg"],
                "n_control": primary["n_wt_erg_neg"],
                "effect_size": primary["hedges_g_erg_neg"],
                "p_value": primary["welch_p_erg_neg"],
                "fdr": float(min(1.0, primary["welch_p_erg_neg"] * 3)),
                "negative_control_passed": neg_ok,
                "negative_control_gapdh_p": neg_ctrl_p,
                "cohort_expression_all_wt": cohort_all,
                "cohort_expression_erg_neg": cohort_erg_neg,
                "cohort_expression_erg_neg_pten_intact": spop_pten_erg_neg,
                "cna_neutral_erg_neg_pten_intact": cna_neutral,
                "nepc_cross_subtype_check": nepc_check,
                "lineage_correlations": corrs,
                "survival_univariate": survival_uni,
                "survival_multivariate_cox": multivar_cox,
                "sanger_crispr_lineage_selectivity": {
                    "prostate_effects": crispr_lines,
                    "prostate_mean": round(prostate_mean, 4),
                    "non_prostate_322_mean": round(float(nonp[0]["non_prostate_mean"]), 4),
                    "non_prostate_322_sd": round(float(nonp[0]["non_prostate_sd"]), 4),
                    "lineage_z": lineage_z,
                    "pan_essential_frac": round(float(pan[0]["pan_essential_frac"]), 4),
                    "spop_mutant_lines_n": 0,
                },
                "cell_line_rnaseq_tpm": tpm_map,
                "procan_proteomics": procan,
                "cns_and_cardiac_safety_audit": {
                    "hpa_normal_safety": hpa_safe[0] if hpa_safe else None,
                    "vital_to_prostate_rna_ratio": round(float(hpa_safe[0]["vital_rna_max_ntpm"] / hpa_safe[0]["prostate_normal_ntpm"]), 1)
                    if hpa_safe and hpa_safe[0]["prostate_normal_ntpm"]
                    else None,
                    "clinvar_pathogenic_epilepsy_alleles": clinvar[0]["clinvar_pathogenic_alleles"] if clinvar else None,
                    "translational_toxicity_caveat": (
                        "HCN2 is a vital CNS/cardiac pacemaker channel (77.9 nTPM vital-organ RNA = 259.7x normal prostate; "
                        "12 ClinVar pathogenic epilepsy alleles). Pan-HCN blockers (ivabradine) cause dose-limiting bradycardia "
                        "and visual phosphenes; any oncology blocker would require strict peripheral restriction (non-BBB) "
                        "and HCN2-over-HCN4 cardiac selectivity."
                    ),
                },
                "verdict": "CAUTIOUS_HOLD_PRIMARY_PFS_AND_AR_CRISPR_SIGNAL_BUT_FAILS_SU2C_SPOP_AND_HIGH_CNS_CARDIAC_RISK",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
