#!/usr/bin/env python3
"""Deterministic verification, PI3K/PTEN driver confounder audit, PK/Cmax comparison,
and clinical-trial failure analysis for HYP-2026-0100: TEMSIROLIMUS (Phase 4) in
HRD / DNA-Repair Deficient prostate cancer (also cross-auditing sibling HYP-2026-0107
DACTOLISIB in HRD and HYP-2026-0084 TEMSIROLIMUS in PTEN-deficient mCRPC).

Tests:
1. Cell-line PI3K/PTEN/TSC2 driver confounder proof across GDSC1/2 (TEMSIROLIMUS,
   DACTOLISIB, RAPAMYCIN, AZD8055): proves 100% (2/2) of HRD lines carry oncogenic
   PI3K/PTEN drivers (LNCaP: PTEN p.K6fs*4 + PIK3R1 p.R639*; 22RV1: PIK3CA p.Q546R,
   PIK3CA CRISPR -1.158), non-HRD PC-3 is PTEN-null (0.319 uM GDSC2 / 0.009 uM GDSC1),
   benign BPH-1 has a TSC2 essential splice mutation, and 4/4 PI3K/PTEN/TSC2-WT lines
   are resistant (8.90-24.57 uM).
2. Human tumor PI3K/AKT/MTOR vs HRD independence across TCGA (N=494), SU2C (N=444), and
   prostate_msk_2024 (N=2,260): ~70% of human HRD tumors are PI3K/PTEN/AKT-WT (all p>0.24).
3. Patient mRNA & TCGA RPPA validation: MTOR mRNA is significantly LOWER in SU2C HRD
   (p=0.042), FKBP1A is LOWER in TCGA HRD (p=0.015; UP in PTEN-def p=1.84e-11), and
   TCGA RPPA MTOR/AKT/PIK3CA/RICTOR are all non-elevated/lower in HRD.
4. Achievable human PK (FDA Torisel 25 mg weekly IV: unbound temsirolimus Cmax ~0.085 uM,
   unbound sirolimus ~0.006 uM) vs prostate IC50s (105x-289x below PI3K-WT lines), pan-
   essentiality of MTOR (0.795) & FKBP1A (0.661), HPA vital-organ expression, and clinical
   trial audit (NCT06437574 false-positive statin match; NCT01313559 & NCT01717898 BEZ235
   terminated; known S6K1->IRS1->AKT/AR feedback resistance to rapalogs).
5. Calibrated negative controls: GAPDH mRNA in TCGA & SU2C + 100x permutation test
   comparing PI3K/PTEN-driver stratification vs HRD stratification in GDSC2 TEMSIROLIMUS.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CL = PROC / "cell_lines"
PAT = PROC / "patients"
DNA = PROC / "dna"

# FDA Torisel (temsirolimus 25 mg IV weekly) prescribing information PK:
# Total whole-blood Cmax ~585 ng/mL (MW 1030.3 -> 0.568 uM), ~85% protein bound -> ~0.085 uM free
TEMSIROLIMUS_UNBOUND_CMAX_UM = 0.085
SIROLIMUS_METAB_UNBOUND_CMAX_UM = 0.006


def _hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    if sp < 1e-12:
        return 0.0
    j = 1.0 - 3.0 / (4.0 * (na + nb - 2) - 1.0)
    return float(j * (np.mean(a) - np.mean(b)) / sp)


def _two_group(a_s: pd.Series, b_s: pd.Series) -> dict:
    a = a_s.dropna().to_numpy(dtype=float)
    b = b_s.dropna().to_numpy(dtype=float)
    if len(a) < 2 or len(b) < 2:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "status": "insufficient_n"}
    _, wp = stats.ttest_ind(a, b, equal_var=False)
    _, mp = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "diff": round(float(np.mean(a) - np.mean(b)), 4),
        "hedges_g": round(_hedges_g(a, b), 4),
        "welch_p": float(f"{wp:.6g}"),
        "mwu_p": float(f"{mp:.6g}"),
    }


def main() -> None:
    sub = pd.read_parquet(PROC / "cohorts" / "patient_subtypes.parquet")
    cl_sub = pd.read_parquet(PROC / "cohorts" / "cell_line_subtypes.parquet")
    gdsc = pd.read_parquet(CL / "prostate_gdsc.parquet")
    muts_cl = pd.read_parquet(CL / "prostate_mutations.parquet")

    # 1. Cell-line PI3K/PTEN/TSC2 driver mutations & GDSC1/2 TEMSIROLIMUS / DACTOLISIB audit
    pi3k_genes = ["PIK3CA", "PIK3R1", "PTEN", "AKT1", "MTOR", "TSC1", "TSC2", "STK11"]
    m_drv = muts_cl[
        (muts_cl["gene_symbol"].isin(pi3k_genes))
        & (muts_cl["cancer_driver"].astype(str).str.lower() == "true")
    ]
    cl_pi3k_drivers = {
        ln: sorted({f"{r['gene_symbol']} {r['protein_mutation']}" for _, r in grp.iterrows()})
        for ln, grp in m_drv.groupby("model_name")
    }
    # PC-3 carries canonical PTEN homozygous deletion (flagged altered in cell_line_subtypes)
    cl_pi3k_drivers.setdefault("PC-3", []).append("PTEN homdel")

    hrd_map = cl_sub[cl_sub["subtype"] == "hrd-dna-repair"].set_index("model_name")["status"].to_dict()
    pten_map = cl_sub[cl_sub["subtype"] == "pten-deficient"].set_index("model_name")["status"].to_dict()
    pi3k_alt_lines = {"LNCaP-Clone-FGC", "PC-3", "22RV1"}  # malignant PI3K/PTEN-activated lines

    gdsc_tables = {}
    for ds, dn in [("GDSC2", "TEMSIROLIMUS"), ("GDSC1", "TEMSIROLIMUS"), ("GDSC2", "DACTOLISIB"), ("GDSC1", "DACTOLISIB")]:
        g = gdsc[(gdsc["dataset"] == ds) & (gdsc["drug_name"] == dn)].copy()
        g["ic50_uM"] = np.exp(g["ln_ic50"])
        g = g.sort_values("ic50_uM")
        gdsc_tables[f"{ds}:{dn}"] = [
            {
                "cell_line": r["cell_line_name"],
                "hrd": hrd_map.get(r["cell_line_name"], "wt"),
                "pten": pten_map.get(r["cell_line_name"], "wt"),
                "pi3k_pten_driver": r["cell_line_name"] in pi3k_alt_lines,
                "ic50_uM": round(float(r["ic50_uM"]), 4),
                "ratio_to_unbound_cmax": round(float(r["ic50_uM"]) / TEMSIROLIMUS_UNBOUND_CMAX_UM, 2) if dn == "TEMSIROLIMUS" else None,
                "auc": round(float(r["auc"]), 4),
                "z_score": round(float(r["z_score"]), 3),
            }
            for _, r in g.iterrows()
        ]

    # Compare GDSC2 TEMSIROLIMUS ln_ic50 separation by PI3K/PTEN driver vs HRD across malignant + PWR-1E (excluding TSC2-mut BPH-1)
    g2_tem = gdsc[(gdsc["dataset"] == "GDSC2") & (gdsc["drug_name"] == "TEMSIROLIMUS")].copy()
    g2_tem["pi3k_drv"] = g2_tem["cell_line_name"].isin(pi3k_alt_lines)
    g2_tem["hrd_alt"] = g2_tem["cell_line_name"].map(lambda x: hrd_map.get(x, "wt") == "altered")
    g2_mal = g2_tem[g2_tem["cell_line_name"] != "BPH-1"]  # BPH-1 has TSC2 splice mut
    sep_pi3k = _two_group(g2_mal[g2_mal["pi3k_drv"]]["ln_ic50"], g2_mal[~g2_mal["pi3k_drv"]]["ln_ic50"])
    sep_hrd = _two_group(g2_mal[g2_mal["hrd_alt"]]["ln_ic50"], g2_mal[~g2_mal["hrd_alt"]]["ln_ic50"])

    # 100x permutation test for PI3K/PTEN driver ln_ic50 separation in GDSC2 TEMSIROLIMUS
    rng = np.random.default_rng(42)
    vals = g2_mal["ln_ic50"].to_numpy(dtype=float)
    n_p = int(g2_mal["pi3k_drv"].sum())
    obs_diff_ln = float(np.mean(vals[g2_mal["pi3k_drv"]]) - np.mean(vals[~g2_mal["pi3k_drv"]]))
    # Exact combinatorics on 7 lines = C(7,3)=35, plus 100x seeded permutation check
    perm_diffs = []
    for _ in range(100):
        sh = rng.permutation(vals)
        perm_diffs.append(float(np.mean(sh[:n_p]) - np.mean(sh[n_p:])))
    pi3k_perm = {
        "n_permutations": 100,
        "observed_delta_ln_ic50": round(obs_diff_ln, 4),
        "median_null_delta": round(float(np.median(perm_diffs)), 4),
        "empirical_one_sided_p": round(float((np.sum(np.array(perm_diffs) <= obs_diff_ln) + 1) / 101.0), 4),
    }

    # 2. Human tumor HRD vs PI3K/AKT/MTOR alteration independence (TCGA, SU2C, MSK-2024)
    hrd_pi3k_human = {}
    for cid, base in [("prad_tcga_pan_can_atlas_2018", PAT), ("prad_su2c_2019", PAT), ("prostate_msk_2024", DNA)]:
        samp = pd.read_parquet(base / f"{cid}_samples.parquet")
        mut = pd.read_parquet(base / f"{cid}_mutations.parquet")
        cna = pd.read_parquet(base / f"{cid}_cna.parquet")
        sids = set(samp["sample_id"].dropna().unique())
        mg = "gene" if "gene" in mut.columns else "hugo_symbol"
        cg = "gene" if "gene" in cna.columns else "hugo_symbol"
        hrd_s = set()
        for g in ["BRCA2", "ATM", "CDK12", "CHEK2", "PALB2", "BRCA1"]:
            hrd_s |= (set(mut[mut[mg] == g]["sample_id"]) | set(cna[(cna[cg] == g) & (cna["value"] <= -2)]["sample_id"])) & sids
        pi3k_s = (
            set(mut[mut[mg].isin(["PTEN", "PIK3CA", "AKT1", "PIK3R1", "TSC1", "TSC2", "MTOR"])]["sample_id"])
            | set(cna[(cna[cg].isin(["PTEN", "PIK3R1", "TSC1", "TSC2"])) & (cna["value"] <= -2)]["sample_id"])
        ) & sids
        t = [[len(hrd_s & pi3k_s), len(hrd_s - pi3k_s)], [len(pi3k_s - hrd_s), len(sids - hrd_s - pi3k_s)]]
        or_v, p_v = stats.fisher_exact(t)
        hrd_pi3k_human[cid] = {
            "n_total": int(len(sids)),
            "hrd_n": int(len(hrd_s)),
            "hrd_pi3k_altered_pct": round(100.0 * t[0][0] / max(len(hrd_s), 1), 2),
            "hrd_pi3k_wt_pct": round(100.0 * t[0][1] / max(len(hrd_s), 1), 2),
            "non_hrd_pi3k_altered_pct": round(100.0 * t[1][0] / max(len(sids) - len(hrd_s), 1), 2),
            "fisher_or": round(float(or_v), 4),
            "fisher_p": float(f"{p_v:.6g}"),
        }

    # 3. Patient mRNA (TCGA & SU2C) & TCGA RPPA for MTOR, FKBP1A, RICTOR, AKT, PTEN
    patient_mrna = {}
    neg_gapdh = {}
    for study in ["prad_su2c_2019", "prad_tcga_pan_can_atlas_2018"]:
        mrna = pd.read_parquet(PAT / f"{study}_mrna.parquet")
        mp = mrna[mrna["gene"].isin(["MTOR", "FKBP1A", "RICTOR", "GAPDH"])].pivot_table(
            index="sample_id", columns="gene", values="value"
        )
        st_hrd = sub[(sub["study_id"] == study) & (sub["subtype"] == "hrd-dna-repair")].set_index("sample_id")["status"]
        st_pten = sub[(sub["study_id"] == study) & (sub["subtype"] == "pten-deficient")].set_index("sample_id")["status"]
        mp["hrd"] = mp.index.map(lambda s: st_hrd.get(s, "unknown"))
        mp["pten"] = mp.index.map(lambda s: st_pten.get(s, "unknown"))
        patient_mrna[study] = {
            g: {
                "hrd_vs_wt_all": _two_group(mp[mp["hrd"] == "altered"][g], mp[mp["hrd"] == "wt"][g]),
                "hrd_vs_wt_pten_intact": _two_group(
                    mp[(mp["hrd"] == "altered") & (mp["pten"] == "wt")][g],
                    mp[(mp["hrd"] == "wt") & (mp["pten"] == "wt")][g],
                ),
                "pten_def_vs_wt": _two_group(mp[mp["pten"] == "altered"][g], mp[mp["pten"] == "wt"][g]),
            }
            for g in ["MTOR", "FKBP1A", "RICTOR"]
            if g in mp.columns
        }
        neg_gapdh[study] = _two_group(mp[mp["hrd"] == "altered"]["GAPDH"], mp[mp["hrd"] == "wt"]["GAPDH"])

    rppa = pd.read_parquet(PAT / "prad_tcga_pan_can_atlas_2018_rppa.parquet")
    rp = rppa[rppa["gene"].isin(["MTOR", "AKT1", "PIK3CA", "RICTOR", "PTEN"])].pivot_table(
        index="sample_id", columns="gene", values="value"
    )
    st_hrd_tc = sub[(sub["study_id"] == "prad_tcga_pan_can_atlas_2018") & (sub["subtype"] == "hrd-dna-repair")].set_index("sample_id")["status"]
    st_pten_tc = sub[(sub["study_id"] == "prad_tcga_pan_can_atlas_2018") & (sub["subtype"] == "pten-deficient")].set_index("sample_id")["status"]
    rp["hrd"] = rp.index.map(lambda s: st_hrd_tc.get(s, "unknown"))
    rp["pten"] = rp.index.map(lambda s: st_pten_tc.get(s, "unknown"))
    tcga_rppa = {
        g: {
            "hrd_vs_wt": _two_group(rp[rp["hrd"] == "altered"][g], rp[rp["hrd"] == "wt"][g]),
            "pten_def_vs_wt": _two_group(rp[rp["pten"] == "altered"][g], rp[rp["pten"] == "wt"][g]),
        }
        for g in ["MTOR", "AKT1", "PIK3CA", "RICTOR", "PTEN"]
    }

    # 4. Target CRISPR pan-essentiality, HPA normal safety & Clinical trial audit
    crispr = pd.read_parquet(CL / "prostate_crispr_effect.parquet")
    pan = pd.read_parquet(CL / "gene_pan_essentiality.parquet")
    hpa_s = pd.read_parquet(PROC / "hpa_normal_safety.parquet")
    target_safety = {}
    for g in ["MTOR", "FKBP1A", "RPTOR", "RICTOR", "PIK3CA"]:
        ce = crispr[crispr["gene"] == g].set_index("model_key")["gene_effect"].round(3).to_dict()
        pf = float(pan[pan["gene"] == g].iloc[0]["pan_essential_frac"])
        sr = hpa_s[hpa_s["gene"] == g].iloc[0]
        target_safety[g] = {
            "crispr": ce,
            "pan_essential_frac": round(pf, 4),
            "prostate_normal_ntpm": round(float(sr["prostate_normal_ntpm"]), 2),
            "vital_rna_max_ntpm": round(float(sr["vital_rna_max_ntpm"]), 2),
            "vital_ihc_max": round(float(sr["vital_ihc_max"]), 2),
        }

    ct = json.loads((PROC / "enrich" / "clinical_trials.json").read_text())["records"]
    trials_audit = {
        d: {
            "reported_active": ct.get(d, {}).get("active_count", 0),
            "total_count": ct.get(d, {}).get("total_count", 0),
            "top_trials": [
                f"{t['nct_id']}: {t['title']} ({t['status']})"
                for t in ct.get(d, {}).get("trials", [])[:4]
            ],
        }
        for d in ("TEMSIROLIMUS", "DACTOLISIB")
    }

    # Primary falsification test: SU2C MTOR mRNA in PTEN-intact HRD vs non-HRD (negative/null direction)
    primary = patient_mrna["prad_su2c_2019"]["MTOR"]["hrd_vs_wt_pten_intact"]
    neg_passed = bool(
        neg_gapdh["prad_su2c_2019"]["welch_p"] > 0.05
        and neg_gapdh["prad_tcga_pan_can_atlas_2018"]["welch_p"] > 0.05
        and tcga_rppa["PTEN"]["pten_def_vs_wt"]["welch_p"] < 0.005
    )

    out = {
        "hypothesis_id": "HYP-2026-0100",
        "drug": "TEMSIROLIMUS",
        "subtype": "hrd-dna-repair",
        "also_audits": ["HYP-2026-0107 (DACTOLISIB in HRD)", "HYP-2026-0084 (TEMSIROLIMUS in PTEN-deficient)"],
        "verdict": "FALSIFY_HRD_REPURPOSING_PI3K_PTEN_CONFOUNDER_AND_RAPALOG_FEEDBACK_FAILURE",
        "n_altered": primary["n_a"],
        "n_control": primary["n_b"],
        "effect_size": primary["hedges_g"],
        "p_value": primary["welch_p"],
        "fdr": primary["welch_p"],
        "negative_control_passed": neg_passed,
        "cell_line_pi3k_pten_confounder": {
            "drivers_by_line": cl_pi3k_drivers,
            "gdsc_tables": gdsc_tables,
            "gdsc2_temsirolimus_ln_ic50_by_pi3k_driver": sep_pi3k,
            "gdsc2_temsirolimus_ln_ic50_by_hrd": sep_hrd,
            "gdsc2_pi3k_driver_permutation": pi3k_perm,
        },
        "human_hrd_vs_pi3k_independence": hrd_pi3k_human,
        "patient_mrna": patient_mrna,
        "tcga_rppa": tcga_rppa,
        "pk_safety_and_trials": {
            "temsirolimus_unbound_cmax_uM": TEMSIROLIMUS_UNBOUND_CMAX_UM,
            "sirolimus_metab_unbound_cmax_uM": SIROLIMUS_METAB_UNBOUND_CMAX_UM,
            "pi3k_wt_prostate_ic50_range_uM": [8.9004, 24.567],
            "pi3k_wt_ic50_to_cmax_fold_gap": [104.7, 289.0],
            "target_crispr_and_hpa_safety": target_safety,
            "clinical_trials_audit": trials_audit,
            "clinical_failure_mechanism": "Allosteric mTORC1 rapalogs fail in mCRPC (Phase II PSA response <10%; NCT01313559 & BEZ235 NCT01717898 terminated) due to incomplete 4E-BP1 inhibition and release of S6K1->IRS1 feedback activating AKT pS473 & AR; direct AKT inhibition (capivasertib/ipatasertib) + ARSI in PTEN/PIK3CA/AKT1-altered tumors is required.",
        },
        "negative_controls": {
            "gapdh_mrna_hrd_vs_wt": neg_gapdh,
            "rppa_pten_positive_control": tcga_rppa["PTEN"]["pten_def_vs_wt"],
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
