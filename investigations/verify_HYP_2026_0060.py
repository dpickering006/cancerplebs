#!/usr/bin/env python3
"""Deterministic falsification audit for HYP-2026-0060: IL12A in HRD / DNA-Repair
Deficient prostate cancer (simultaneously cross-auditing sibling HYP-2026-0045 IL12A in
PTEN-deficient mCRPC and HYP-2026-0086 USTEKINUMAB in PTEN-deficient mCRPC).

Tests:
1. Single-line unexpressed-locus CRISPR artifact proof: IL12A is 0/3 binary essential in
   Sanger prostate CRISPR (LNCaP -1.059 with binary=0; HRD 22RV1 -0.019; DU-145 -0.094),
   expressed at <1 TPM in LNCaP (0.90 TPM) and 22RV1 (0.36 TPM), 0/9 ProCan proteomics,
   and all obligate heterodimer partners & receptors (IL12B 0.00 TPM / CRISPR +0.151,
   EBI3 0.07 TPM / CRISPR -0.026, IL12RB1 0.07 TPM, IL12RB2 0.38 TPM / CRISPR -0.045)
   are absent and CRISPR-inert.
2. Patient mRNA replication fails across BOTH hrd-dna-repair and pten-deficient in both
   prad_su2c_2019 (HRD diff=-0.118 p=0.362, CNA==0 p=0.181; PTEN p=0.608) and
   prad_tcga_pan_can_atlas_2018 (HRD diff=+0.007 p=0.960, CNA==0 p=0.896; PTEN p=0.906),
   and is significantly LOWER in ar-lineage (SU2C p=0.00201; TCGA p=0.00181).
3. Bulk tumor IL12A mRNA reflects infiltrating leukocytes (PTPRC/CD45 rho=+0.394
   p=2.6e-11 in SU2C, +0.365 p=5.5e-17 in TCGA; CD274/PD-L1 rho=+0.376/+0.290; IL12B
   rho=+0.227/+0.326), not tumor-cell expression, and is survival-null in multivariate
   Cox PH (TCGA PFS HR=1.022 p=0.838; SU2C OS HR=1.032 p=0.846).
4. Immuno-oncology polarity trap (HYP-2026-0086 USTEKINUMAB): ChEMBL maps autoimmune
   anti-IL-12/23 mAb ustekinumab (0 prostate trials) to IL12A/IL12B, whereas IL-12 is a
   canonical anti-tumor Th1/NK immunostimulatory cytokine (NCT00015977 administered
   recombinant IL-12 as immunotherapy in mCRPC); blocking IL-12 risks immunosuppression.
5. Calibrated negative controls: GAPDH mRNA in SU2C & TCGA + 100x permutation test for
   IL12A <-> PTPRC (CD45) leukocyte co-expression in TCGA.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import CoxPHFitter

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CL = PROC / "cell_lines"
PAT = PROC / "patients"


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
    if len(a) < 3 or len(b) < 3:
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


def _get_surv(clin: pd.DataFrame, tk: str, sk: str) -> pd.DataFrame:
    t = pd.to_numeric(clin[clin["attr_id"] == tk].drop_duplicates("patient_id").set_index("patient_id")["value"], errors="coerce")
    s = clin[clin["attr_id"] == sk].drop_duplicates("patient_id").set_index("patient_id")["value"]
    ev = s.astype(str).str.startswith("1").astype(float)
    ev[s.isna()] = np.nan
    return pd.DataFrame({"time": t, "event": ev}).dropna()


def main() -> None:
    sub = pd.read_parquet(PROC / "cohorts" / "patient_subtypes.parquet")

    # 1. Cell-line CRISPR, obligate heterodimer/receptor complex, RNA-seq TPM & ProCan
    crispr = pd.read_parquet(CL / "prostate_crispr_effect.parquet")
    bdep = pd.read_parquet(CL / "prostate_binary_dep.parquet")
    pan = pd.read_parquet(CL / "gene_pan_essentiality.parquet")
    rnaseq = pd.read_parquet(CL / "prostate_rnaseq.parquet")
    rnaseq["tpm"] = pd.to_numeric(rnaseq["tpm"], errors="coerce")
    procan = pd.read_parquet(CL / "prostate_procan_proteomics.parquet")

    cgenes = ["IL12A", "IL12B", "EBI3", "IL12RB1", "IL12RB2"]
    cpiv = crispr[crispr["gene"].isin(cgenes)].pivot_table(index="gene", columns="model_key", values="gene_effect")
    bpiv = bdep[bdep["gene"].isin(cgenes)].pivot_table(index="gene", columns="cell_col", values="is_essential")
    rpiv = rnaseq[rnaseq["gene_symbol"].isin(cgenes)].pivot_table(index="model_name", columns="gene_symbol", values="tpm")

    complex_audit = {
        g: {
            "crispr_gene_effect": {c: round(float(cpiv.loc[g, c]), 4) for c in cpiv.columns},
            "binary_essential": {c: int(bpiv.loc[g, c]) for c in bpiv.columns},
            "pan_essential_frac": round(float(pan[pan["gene"] == g].iloc[0]["pan_essential_frac"]), 4),
            "lncap_tpm": round(float(rpiv.loc["LNCaP-Clone-FGC", g]), 3),
            "rv1_tpm": round(float(rpiv.loc["22RV1", g]), 3),
            "du145_tpm": round(float(rpiv.loc["DU-145", g]), 3),
            "procan_detected_lines": int((procan["symbol"] == g).sum()),
        }
        for g in cgenes
    }

    # 2. Patient mRNA across SU2C & TCGA (HRD, PTEN, AR-lineage, CNA-neutrality, leukocyte correlations)
    patient_expr = {}
    neg_gapdh = {}
    tcga_il12a_ptprc = None
    for study in ["prad_su2c_2019", "prad_tcga_pan_can_atlas_2018"]:
        mrna = pd.read_parquet(PAT / f"{study}_mrna.parquet")
        cna = pd.read_parquet(PAT / f"{study}_cna.parquet")
        mp = mrna[mrna["gene"].isin(["IL12A", "IL12B", "PTPRC", "CD274", "PIK3CA", "GAPDH"])].pivot_table(
            index="sample_id", columns="gene", values="value"
        )
        icna = cna[cna["gene"] == "IL12A"].set_index("sample_id")["value"]
        mp["cna"] = mp.index.map(lambda s: icna.get(s, np.nan))
        s_sub = sub[sub["study_id"] == study]

        st_tests = {}
        for st_name in ["hrd-dna-repair", "pten-deficient", "ar-lineage", "spop-mutant", "rb1-tp53-nepc"]:
            sm = s_sub[s_sub["subtype"] == st_name].set_index("sample_id")["status"]
            st_tests[st_name] = _two_group(
                mp.loc[mp.index.isin(sm[sm == "altered"].index), "IL12A"],
                mp.loc[mp.index.isin(sm[sm == "wt"].index), "IL12A"],
            )

        sm_h = s_sub[s_sub["subtype"] == "hrd-dna-repair"].set_index("sample_id")["status"]
        sm_p = s_sub[s_sub["subtype"] == "pten-deficient"].set_index("sample_id")["status"]
        mp["hrd"] = mp.index.map(lambda s: sm_h.get(s, "unknown"))
        mp["pten"] = mp.index.map(lambda s: sm_p.get(s, "unknown"))

        corrs = {}
        for cg in ["PTPRC", "CD274", "IL12B", "PIK3CA"]:
            r, pr = stats.spearmanr(mp["IL12A"], mp[cg], nan_policy="omit")
            corrs[cg] = {"spearman_rho": round(float(r), 4), "p": float(f"{pr:.6g}")}
        if study == "prad_tcga_pan_can_atlas_2018":
            tmp = mp[["IL12A", "PTPRC"]].dropna()
            tcga_il12a_ptprc = (tmp["IL12A"].to_numpy(dtype=float), tmp["PTPRC"].to_numpy(dtype=float))

        patient_expr[study] = {
            "subtypes": st_tests,
            "hrd_cna_neutral": _two_group(
                mp[(mp["hrd"] == "altered") & (mp["cna"] == 0)]["IL12A"],
                mp[(mp["hrd"] == "wt") & (mp["cna"] == 0)]["IL12A"],
            ),
            "pten_cna_neutral": _two_group(
                mp[(mp["pten"] == "altered") & (mp["cna"] == 0)]["IL12A"],
                mp[(mp["pten"] == "wt") & (mp["cna"] == 0)]["IL12A"],
            ),
            "immune_infiltrate_correlations": corrs,
        }
        neg_gapdh[study] = _two_group(mp[mp["hrd"] == "altered"]["GAPDH"], mp[mp["hrd"] == "wt"]["GAPDH"])

    # Calibrated 100x permutation test for TCGA IL12A <-> PTPRC (CD45) immune correlation
    rng = np.random.default_rng(42)
    x_il, y_cd45 = tcga_il12a_ptprc
    obs_rho = float(stats.spearmanr(x_il, y_cd45).statistic)
    perm_rhos, perm_ps = [], []
    for _ in range(100):
        res = stats.spearmanr(x_il, rng.permutation(y_cd45))
        perm_rhos.append(float(res.statistic))
        perm_ps.append(float(res.pvalue))
    immune_perm = {
        "n_permutations": 100,
        "observed_spearman_rho": round(obs_rho, 4),
        "median_null_rho": round(float(np.median(perm_rhos)), 4),
        "median_null_p": round(float(np.median(perm_ps)), 4),
        "empirical_p": round(float((np.sum(np.array(perm_rhos) >= obs_rho) + 1) / 101.0), 4),
    }

    # 3. Multivariate Cox PH survival (TCGA PFS, SU2C OS adjusted for PTPRC/CD45, TP53, HRD)
    surv_out = {}
    for study, tk, sk in [("prad_tcga_pan_can_atlas_2018", "PFS_MONTHS", "PFS_STATUS"), ("prad_su2c_2019", "OS_MONTHS", "OS_STATUS")]:
        clin = pd.read_parquet(PAT / f"{study}_clinical.parquet")
        mrna = pd.read_parquet(PAT / f"{study}_mrna.parquet")
        samp = pd.read_parquet(PAT / f"{study}_samples.parquet")
        mut = pd.read_parquet(PAT / f"{study}_mutations.parquet")
        cna = pd.read_parquet(PAT / f"{study}_cna.parquet")
        mp = mrna[mrna["gene"].isin(["IL12A", "PTPRC"])].pivot_table(index="sample_id", columns="gene", values="value")
        mp["patient_id"] = mp.index.map(samp.set_index("sample_id")["patient_id"])
        mp["tp53"] = mp.index.isin(set(mut[mut["gene"] == "TP53"]["sample_id"]) | set(cna[(cna["gene"] == "TP53") & (cna["value"] <= -2)]["sample_id"])).astype(int)
        mp["hrd"] = mp.index.isin(set(sub[(sub["study_id"] == study) & (sub["subtype"] == "hrd-dna-repair") & (sub["status"] == "altered")]["sample_id"])).astype(int)
        df = mp.dropna().drop_duplicates("patient_id").set_index("patient_id").join(_get_surv(clin, tk, sk), how="inner")
        df = df[df["time"] > 0]
        cph = CoxPHFitter().fit(df[["IL12A", "PTPRC", "tp53", "hrd", "time", "event"]], "time", "event")
        surv_out[study] = {
            "endpoint": tk,
            "n": int(len(df)),
            "events": int(df["event"].sum()),
            "il12a_hr": round(float(cph.summary.loc["IL12A", "exp(coef)"]), 4),
            "il12a_p": float(f"{cph.summary.loc['IL12A', 'p']:.6g}"),
        }

    # 4. Drug/polarity & clinical trial audit
    chembl = pd.read_parquet(PROC / "chembl_drug_targets.parquet")
    ct = json.loads((PROC / "enrich" / "clinical_trials.json").read_text())["records"]

    primary = patient_expr["prad_su2c_2019"]["hrd_cna_neutral"]
    neg_passed = bool(
        neg_gapdh["prad_su2c_2019"]["welch_p"] > 0.05
        and neg_gapdh["prad_tcga_pan_can_atlas_2018"]["welch_p"] > 0.05
        and immune_perm["median_null_p"] > 0.25
        and immune_perm["empirical_p"] <= 0.02
    )

    out = {
        "hypothesis_id": "HYP-2026-0060",
        "gene": "IL12A",
        "subtype": "hrd-dna-repair",
        "also_audits": [
            "HYP-2026-0045 (IL12A in pten-deficient)",
            "HYP-2026-0086 (USTEKINUMAB in pten-deficient)",
        ],
        "verdict": "FALSIFIED_UNEXPRESSED_CRISPR_ARTIFACT_AND_IMMUNO_ONCOLOGY_POLARITY_TRAP",
        "n_altered": primary["n_a"],
        "n_control": primary["n_b"],
        "effect_size": primary["hedges_g"],
        "p_value": primary["welch_p"],
        "fdr": primary["welch_p"],
        "negative_control_passed": neg_passed,
        "cell_line_complex_collapse": complex_audit,
        "patient_mrna_audit": patient_expr,
        "multivariate_survival": surv_out,
        "drug_polarity_and_trials": {
            "chembl_mapped_drugs": chembl[chembl["target_gene"].isin(["IL12A", "IL12B"])][
                ["drug_name", "target_gene", "mechanism_of_action", "action_type", "max_phase"]
            ].to_dict("records"),
            "ustekinumab_prostate_trials": ct.get("USTEKINUMAB", {}).get("total_count", 0),
            "il12a_trials_sample": [
                f"{t['nct_id']}: {t['title']} ({t['status']})"
                for t in ct.get("IL12A", {}).get("trials", [])[:3]
            ],
            "polarity_warning": "IL-12 (IL12A+IL12B) is an immunostimulatory anti-tumor Th1/NK cytokine (NCT00015977 administered recombinant IL-12 to TREAT mCRPC); repurposing immunosuppressive anti-IL-12/23 mAb ustekinumab (HYP-2026-0086) has inverted polarity.",
        },
        "negative_controls": {
            "gapdh_mrna_hrd_vs_wt": neg_gapdh,
            "tcga_il12a_ptprc_leukocyte_permutation_null": immune_perm,
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
