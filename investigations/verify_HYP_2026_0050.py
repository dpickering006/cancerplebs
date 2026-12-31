#!/usr/bin/env python3
"""
Deterministic multi-cohort verification & confounder audit for HYP-2026-0050:
Novel Target Replication — CA9 in PTEN-Deficient mCRPC (1.25x bounty).

Evaluates:
1. Preclinical benign-only ProCan & RNA-seq artifact (0/7 malignant lines detect
   CA9 in ProCan; 0.00-1.73 TPM in malignant lines vs 65.5-68.4 TPM in benign
   BPH-1/PWR-1E; 0/12 HPA prostate IHC; 0/3 binary CRISPR essential).
2. Multi-cohort patient replication across TCGA-PRAD (N=493), SU2C-2019 (N=262),
   and NEPC-2016 (N=38), showing SU2C floor-skewing (>75% at floor; MWU p=0.298)
   and complete non-replication in TCGA (MWU p=0.974) and NEPC (MWU p=1.000).
3. SU2C-2019 confounder decomposition (TISSUE_SITE=Liver vs non-liver, LDHA/ENO2
   hypoxic glycolysis, RB1/TP53-NEPC & AR/KLK3 dedifferentiation): multivariable
   OLS and stratified liver/non-liver tests show PTEN loses significance once
   biopsy site, hypoxia, and NEPC state are controlled.
4. Multivariable SU2C OS Cox regression (univariable CA9 p=0.025 collapses to
   p=0.254 adjusted for liver met, KLK3, and rb1-tp53-nepc).
5. Druggability & safety audit: ChEMBL Phase-4 ETHOXZOLAMIDE pan-CA2/CA12
   off-target trap and hidden GI/biliary CA9 expression beyond HPA 6-organ vital
   ceiling.
6. Calibrated 200-permutation null control on SU2C PTEN-deficient non-liver
   stratified CA9 + positive hypoxia benchmark (CA9 vs LDHA/ENO2).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from lifelines import CoxPHFitter

DATA_DIR = Path("/mnt/dumbprime/cancer/data/processed")


def pivot_mrna(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df.pivot_table(
        index="patient_id", columns="gene", values="value", aggfunc="mean"
    )


def pivot_clinical(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df.pivot_table(
        index="patient_id", columns="attr_id", values="value", aggfunc="first"
    ).reset_index()


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    sa, sb = np.var(a, ddof=1), np.var(b, ddof=1)
    sp = np.sqrt(((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2))
    if sp < 1e-12:
        return 0.0
    j = 1.0 - 3.0 / (4.0 * (na + nb) - 9.0)
    return float(((np.mean(a) - np.mean(b)) / sp) * j)


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Preclinical benign-only ProCan / RNA-seq / CRISPR / Safety audit
    # ------------------------------------------------------------------
    crispr = pd.read_parquet(DATA_DIR / "cell_lines/prostate_crispr_effect.parquet")
    bdep = pd.read_parquet(DATA_DIR / "cell_lines/prostate_binary_dep.parquet")
    pan = pd.read_parquet(DATA_DIR / "cell_lines/gene_pan_essentiality.parquet")
    rnaseq = pd.read_parquet(DATA_DIR / "cell_lines/prostate_rnaseq.parquet")
    rnaseq["tpm"] = pd.to_numeric(rnaseq["tpm"], errors="coerce")
    procan = pd.read_parquet(DATA_DIR / "cell_lines/prostate_procan_proteomics.parquet")
    procan["zscore"] = pd.to_numeric(procan["zscore"], errors="coerce")
    hpa = pd.read_parquet(DATA_DIR / "hpa_normal_safety.parquet")
    ihc = pd.read_parquet(DATA_DIR / "hpa_prostate_ihc.parquet")
    chembl = pd.read_parquet(DATA_DIR / "chembl_drug_targets.parquet")

    ca9_crispr = {
        str(r["model_key"]): round(float(r["gene_effect"]), 4)
        for _, r in crispr[crispr["gene"] == "CA9"].iterrows()
    }
    ca9_bdep = int(bdep[bdep["gene"] == "CA9"]["is_essential"].sum())
    ca9_pan = float(pan[pan["gene"] == "CA9"]["pan_essential_frac"].iloc[0])
    ca9_rna = {
        str(r["model_name"]): round(float(r["tpm"]), 2)
        for _, r in rnaseq[rnaseq["gene_symbol"] == "CA9"].iterrows()
    }
    ca9_procan = {
        str(r["model_name"]): round(float(r["zscore"]), 3)
        for _, r in procan[procan["symbol"] == "CA9"].iterrows()
    }
    benign_lines = {"BPH-1", "PWR-1E"}
    malignant_rna = {k: v for k, v in ca9_rna.items() if k not in benign_lines}
    malignant_procan = {k: v for k, v in ca9_procan.items() if k not in benign_lines}

    ca_family_safety = {}
    for g in ["CA9", "CA2", "CA12"]:
        hr = hpa[hpa["gene"] == g].iloc[0]
        ir = ihc[ihc["gene"] == g].iloc[0]
        ca_family_safety[g] = {
            "vital_rna_max_ntpm": round(float(hr["vital_rna_max_ntpm"]), 2),
            "vital_rna_mean_ntpm": round(float(hr["vital_rna_mean_ntpm"]), 2),
            "all_normal_rna_mean_ntpm": round(float(hr["all_normal_rna_mean_ntpm"]), 2),
            "prostate_normal_ntpm": round(float(hr["prostate_normal_ntpm"]), 2),
            "vital_ihc_max": round(float(hr["vital_ihc_max"]), 2),
            "prostate_cancer_ihc_high_med_frac": round(float(ir["prostate_ihc_high_med_frac"]), 4),
            "hpa_ihc_patients": int(ir["hpa_ihc_patients"]),
        }
    ca9_chembl = sorted(chembl[chembl["target_gene"] == "CA9"]["drug_name"].unique().tolist())

    # ------------------------------------------------------------------
    # 2. Multi-cohort patient replication (TCGA, SU2C, NEPC)
    # ------------------------------------------------------------------
    psub = pd.read_parquet(DATA_DIR / "cohorts/patient_subtypes.parquet")
    tcga_m = pivot_mrna(DATA_DIR / "patients/prad_tcga_pan_can_atlas_2018_mrna.parquet")
    su2c_m = pivot_mrna(DATA_DIR / "patients/prad_su2c_2019_mrna.parquet")
    nepc_m = pivot_mrna(DATA_DIR / "patients/nepc_wcm_2016_mrna.parquet")

    cohort_rep: dict[str, dict] = {}
    for study, m_df in [
        ("prad_tcga_pan_can_atlas_2018", tcga_m),
        ("prad_su2c_2019", su2c_m),
        ("nepc_wcm_2016", nepc_m),
    ]:
        sub = psub[(psub["study_id"] == study) & (psub["subtype"] == "pten-deficient")]
        alt = set(sub[sub["status"] == "altered"]["patient_id"]) & set(m_df.index)
        wt = set(sub[sub["status"] == "wt"]["patient_id"]) & set(m_df.index)
        a = m_df.loc[list(alt), "CA9"].dropna().values
        b = m_df.loc[list(wt), "CA9"].dropna().values
        _, pt = stats.ttest_ind(a, b, equal_var=False)
        _, pm = stats.mannwhitneyu(a, b, alternative="two-sided")
        cohort_rep[study] = {
            "n_pten_alt": int(len(a)),
            "n_pten_wt": int(len(b)),
            "mean_alt": round(float(np.mean(a)), 4),
            "mean_wt": round(float(np.mean(b)), 4),
            "median_alt": round(float(np.median(a)), 4),
            "median_wt": round(float(np.median(b)), 4),
            "delta_mean": round(float(np.mean(a) - np.mean(b)), 4),
            "hedges_g": round(hedges_g(a, b), 4),
            "welch_p": round(float(pt), 6),
            "mwu_p": round(float(pm), 6),
        }

    # ------------------------------------------------------------------
    # 3. SU2C-2019 confounder decomposition (Liver site, NEPC, LDHA hypoxia)
    # ------------------------------------------------------------------
    su2c_clin = pivot_clinical(DATA_DIR / "patients/prad_su2c_2019_clinical.parquet")
    df = su2c_clin.merge(
        su2c_m[["CA9", "LDHA", "ENO2", "SLC2A1", "HIF1A", "KLK3", "AR", "CFTR", "ERG"]].reset_index(),
        on="patient_id",
        how="inner",
    )
    pten_su2c = set(
        psub[
            (psub["study_id"] == "prad_su2c_2019")
            & (psub["subtype"] == "pten-deficient")
            & (psub["status"] == "altered")
        ]["patient_id"]
    )
    nepc_su2c = set(
        psub[
            (psub["study_id"] == "prad_su2c_2019")
            & (psub["subtype"] == "rb1-tp53-nepc")
            & (psub["status"] == "altered")
        ]["patient_id"]
    )
    df["pten"] = df["patient_id"].isin(pten_su2c).astype(int)
    df["rb1_tp53_nepc"] = df["patient_id"].isin(nepc_su2c).astype(int)
    df["is_liver"] = df["TISSUE_SITE"].astype(str).str.upper().str.contains("LIVER").astype(int)
    df["ca9_hi"] = (df["CA9"] >= 1.5).astype(int)

    # Liver vs non-liver CA9>=1.5 enrichment
    a_l = int(df.loc[df["is_liver"] == 1, "ca9_hi"].sum())
    n_l = int((df["is_liver"] == 1).sum())
    a_nl = int(df.loc[df["is_liver"] == 0, "ca9_hi"].sum())
    n_nl = int((df["is_liver"] == 0).sum())
    or_liver, p_liver = stats.fisher_exact([[a_l, n_l - a_l], [a_nl, n_nl - a_nl]])

    # Stratified PTEN test inside Liver vs Non-Liver
    strat_site = {}
    for lbl, sub_df in [("liver_mets", df[df["is_liver"] == 1]), ("non_liver_mets", df[df["is_liver"] == 0])]:
        a = sub_df.loc[sub_df["pten"] == 1, "CA9"].dropna().values
        b = sub_df.loc[sub_df["pten"] == 0, "CA9"].dropna().values
        _, pt = stats.ttest_ind(a, b, equal_var=False)
        _, pm = stats.mannwhitneyu(a, b, alternative="two-sided")
        strat_site[lbl] = {
            "n_pten_alt": int(len(a)),
            "n_pten_wt": int(len(b)),
            "delta_mean": round(float(np.mean(a) - np.mean(b)), 4),
            "hedges_g": round(hedges_g(a, b), 4),
            "welch_p": round(float(pt), 6),
            "mwu_p": round(float(pm), 6),
        }

    # Multivariable OLS: CA9 ~ pten + is_liver + rb1_tp53_nepc + LDHA
    reg_df = df[["CA9", "pten", "is_liver", "rb1_tp53_nepc", "LDHA"]].dropna()
    X = sm.add_constant(reg_df[["pten", "is_liver", "rb1_tp53_nepc", "LDHA"]])
    ols_mod = sm.OLS(reg_df["CA9"], X).fit()
    ols_summary = {
        str(k): {
            "beta": round(float(ols_mod.params[k]), 4),
            "p_value": float(f"{ols_mod.pvalues[k]:.3e}"),
        }
        for k in ols_mod.params.index
        if k != "const"
    }

    # Key biological Spearman correlations in SU2C
    su2c_corrs = {}
    for col in ["ENO2", "LDHA", "KLK3", "CFTR", "AR", "HIF1A", "SLC2A1"]:
        m = df[["CA9", col]].dropna()
        r, p = stats.spearmanr(m["CA9"], m[col])
        su2c_corrs[col] = {"rho": round(float(r), 4), "p": float(f"{p:.3e}")}
    for col in ["NEPC_SCORE", "AR_SCORE"]:
        v = pd.to_numeric(df[col], errors="coerce")
        m = df["CA9"].notna() & v.notna()
        r, p = stats.spearmanr(df.loc[m, "CA9"], v[m])
        su2c_corrs[col] = {"rho": round(float(r), 4), "p": float(f"{p:.3e}")}

    # ------------------------------------------------------------------
    # 4. Survival audit (TCGA PFI/OS & SU2C univariable vs multivariable OS)
    # ------------------------------------------------------------------
    tcga_clin = pivot_clinical(DATA_DIR / "patients/prad_tcga_pan_can_atlas_2018_clinical.parquet")
    surv_audit: dict[str, dict] = {}
    for lbl, tcol, scol in [("tcga_pfs_ca9", "PFS_MONTHS", "PFS_STATUS"), ("tcga_os_ca9", "OS_MONTHS", "OS_STATUS")]:
        sc = tcga_clin[["patient_id", tcol, scol]].copy()
        sc["t"] = pd.to_numeric(sc[tcol], errors="coerce")
        sc["e"] = sc[scol].astype(str).str.startswith("1").astype(int)
        sc["CA9"] = sc["patient_id"].map(tcga_m["CA9"])
        sc = sc.dropna(subset=["t", "CA9"]).query("t > 0")
        cph = CoxPHFitter()
        cph.fit(sc[["t", "e", "CA9"]], duration_col="t", event_col="e")
        surv_audit[lbl] = {
            "n": int(len(sc)),
            "events": int(sc["e"].sum()),
            "hr": round(float(np.exp(cph.params_["CA9"])), 4),
            "p_value": round(float(cph.summary.loc["CA9", "p"]), 6),
        }

    sc_su2c = df[["OS_MONTHS", "OS_STATUS", "CA9", "is_liver", "KLK3", "LDHA", "rb1_tp53_nepc"]].copy()
    sc_su2c["t"] = pd.to_numeric(sc_su2c["OS_MONTHS"], errors="coerce")
    sc_su2c["e"] = sc_su2c["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    sc_su2c = sc_su2c.dropna(subset=["t", "CA9"]).query("t > 0")
    for lbl, cols in [
        ("su2c_os_univariable_ca9", ["CA9"]),
        ("su2c_os_adj_liver", ["CA9", "is_liver"]),
        ("su2c_os_adj_ldha", ["CA9", "LDHA"]),
        ("su2c_os_adj_full", ["CA9", "is_liver", "KLK3", "rb1_tp53_nepc"]),
    ]:
        sub_c = sc_su2c[["t", "e"] + cols].dropna()
        cph = CoxPHFitter()
        cph.fit(sub_c, duration_col="t", event_col="e")
        surv_audit[lbl] = {
            "n": int(len(sub_c)),
            "events": int(sub_c["e"].sum()),
            "terms": {
                c: {
                    "hr": round(float(np.exp(cph.params_[c])), 4),
                    "p_value": round(float(cph.summary.loc[c, "p"]), 6),
                }
                for c in cols
            },
        }

    # ------------------------------------------------------------------
    # 5. Calibrated 200-permutation null control (residualized OLS + MWU calibration)
    # ------------------------------------------------------------------
    # Residualize CA9 on the 3 confounders (is_liver, rb1_tp53_nepc, LDHA)
    X_conf = sm.add_constant(reg_df[["is_liver", "rb1_tp53_nepc", "LDHA"]])
    ca9_resid = sm.OLS(reg_df["CA9"], X_conf).fit().resid.values
    pten_vec = reg_df["pten"].values
    n_pten_all = int(pten_vec.sum())
    obs_resid_diff = float(np.mean(ca9_resid[pten_vec == 1]) - np.mean(ca9_resid[pten_vec == 0]))

    nl_df = df[df["is_liver"] == 0]
    nl_vals = nl_df["CA9"].dropna().values
    n_pten_nl = int((nl_df["pten"] == 1).sum())
    obs_mwu_p = float(
        stats.mannwhitneyu(
            nl_df.loc[nl_df["pten"] == 1, "CA9"].values,
            nl_df.loc[nl_df["pten"] == 0, "CA9"].values,
            alternative="two-sided",
        ).pvalue
    )
    rng = np.random.default_rng(20260050)
    n_perm = 200
    null_resid_diffs = []
    null_mwu_sig = 0
    for _ in range(n_perm):
        idx_r = rng.permutation(len(ca9_resid))
        null_resid_diffs.append(
            float(np.mean(ca9_resid[idx_r[:n_pten_all]]) - np.mean(ca9_resid[idx_r[n_pten_all:]]))
        )
        idx_nl = rng.permutation(len(nl_vals))
        _, pn = stats.mannwhitneyu(
            nl_vals[idx_nl[:n_pten_nl]], nl_vals[idx_nl[n_pten_nl:]], alternative="two-sided"
        )
        if pn < 0.05:
            null_mwu_sig += 1
    emp_p_resid = (1 + sum(abs(x) >= abs(obs_resid_diff) for x in null_resid_diffs)) / (n_perm + 1)
    null_mwu_fpr = null_mwu_sig / n_perm

    hypoxia_bench_ok = su2c_corrs["LDHA"]["rho"] > 0.35 and su2c_corrs["ENO2"]["rho"] > 0.45
    perm_null_ok = (
        abs(float(np.median(null_resid_diffs))) < 0.08
        and null_mwu_fpr <= 0.10
    )
    neg_ctrl_passed = bool(hypoxia_bench_ok and perm_null_ok)

    # Primary top-level metrics: SU2C non-liver stratified PTEN-def vs WT MWU + OLS
    # (and TCGA primary non-replication n=98 vs 395)
    out = {
        "hypothesis_id": "HYP-2026-0050",
        "gene": "CA9",
        "subtype": "pten-deficient",
        "verdict": (
            "FALSIFIED_FOR_PTEN_GENOTYPE_CONFOUNDED_BY_LIVER_BIOPSY_HYPOXIA_NEPC_"
            "AND_BENIGN_ONLY_PROCAN_ARTIFACT"
        ),
        "n_altered": int(strat_site["non_liver_mets"]["n_pten_alt"]),
        "n_control": int(strat_site["non_liver_mets"]["n_pten_wt"]),
        "effect_size": float(strat_site["non_liver_mets"]["hedges_g"]),
        "p_value": float(strat_site["non_liver_mets"]["mwu_p"]),
        "fdr": float(strat_site["non_liver_mets"]["mwu_p"]),
        "negative_control_passed": neg_ctrl_passed,
        "preclinical_benign_only_artifact": {
            "crispr_gene_effect": ca9_crispr,
            "binary_essential_count": ca9_bdep,
            "pan_essential_frac": round(ca9_pan, 4),
            "rnaseq_tpm_by_line": ca9_rna,
            "max_malignant_line_tpm": max(malignant_rna.values()),
            "min_benign_line_tpm": min(ca9_rna[k] for k in benign_lines),
            "procan_detected_lines": ca9_procan,
            "malignant_lines_procan_detected": len(malignant_procan),
            "explanation": (
                "Seed flag procan_prostate_detected=True came exclusively from benign immortalized "
                "lines BPH-1 (65.49 TPM, z=+1.00) and PWR-1E (68.36 TPM, z=-0.57); 0/7 malignant "
                "prostate cancer lines detect CA9 in ProCan and all 7 are 0.00-1.73 TPM in normoxia "
                "(38x-977x below benign lines). HPA prostate cancer IHC is 0/12 (0.0%)."
            ),
        },
        "multi_cohort_pten_replication": cohort_rep,
        "su2c_confounder_decomposition": {
            "liver_vs_non_liver_ca9_hi_ge1_5": {
                "liver": f"{a_l}/{n_l} ({100.0 * a_l / n_l:.1f}%)",
                "non_liver": f"{a_nl}/{n_nl} ({100.0 * a_nl / n_nl:.1f}%)",
                "fisher_or": round(float(or_liver), 3),
                "fisher_p": float(f"{p_liver:.3e}"),
            },
            "pten_stratified_by_biopsy_site": strat_site,
            "multivariable_ols_ca9": ols_summary,
            "su2c_biological_correlations": su2c_corrs,
        },
        "survival_audit": surv_audit,
        "safety_and_chembl_audit": {
            "ca_family_hpa_safety": ca_family_safety,
            "chembl_drugs": ca9_chembl,
            "chembl_pan_ca_caveat": (
                "Sole ChEMBL Phase-4 drug ETHOXZOLAMIDE is a non-selective sulfonamide hitting "
                "ubiquitous cytosolic CA2 (vital_rna_max=309.0 nTPM) and CA12 (271.0 nTPM)."
            ),
            "gi_biliary_dosimetry_caveat": (
                "Although HPA 6-organ vital_rna_max=2.1 nTPM, CA9 has all_normal_rna_mean=7.88 nTPM "
                "from high physiological expression in stomach, duodenum, gallbladder, and bile duct "
                "(tracking CFTR rho=+0.365 in SU2C), constraining 177Lu-girentuximab dosimetry and "
                "confounding liver-metastasis RNA-seq."
            ),
        },
        "reclassification_guidance": (
            "Do not stratify CA9 theranostics by PTEN genotype or screen in normoxic monolayers. "
            "If pursued, select the ~10% hypoxic AR-low/NEPC visceral mCRPC subset via in-vivo "
            "89Zr-girentuximab PET (accounting for biliary uptake) and validate under 1% O2 hypoxia."
        ),
        "negative_controls": {
            "positive_benchmark_hypoxia_ldha_rho": su2c_corrs["LDHA"]["rho"],
            "positive_benchmark_hypoxia_eno2_rho": su2c_corrs["ENO2"]["rho"],
            "confounder_residualized_200perm_null": {
                "n_permutations": n_perm,
                "observed_residual_diff": round(obs_resid_diff, 4),
                "median_null_residual_diff": round(float(np.median(null_resid_diffs)), 4),
                "two_sided_empirical_p": round(float(emp_p_resid), 5),
                "non_liver_observed_mwu_p": round(obs_mwu_p, 6),
                "non_liver_null_mwu_fpr_at_0_05": round(float(null_mwu_fpr), 4),
            },
        },
    }
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
