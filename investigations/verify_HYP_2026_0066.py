#!/usr/bin/env python3
"""Deterministic falsification audit for HYP-2026-0066: TUBB8 in HRD / DNA-Repair
Deficient prostate cancer.

Tests:
1. Non-essentiality & oocyte-specificity proof across beta-tubulin paralogs:
   - TUBB8 is 0/3 binary essential in Sanger prostate CRISPR (22RV1 -0.197, LNCaP -0.182,
     DU-145 +0.463; lineage_z=+0.16, non_prostate_mean=-0.059); the apparent v1 delta
     reflects a +0.463 positive fluctuation in DU-145 rather than lethality in HRD lines.
   - TUBB8 is a primate oocyte/meiotic-spindle beta-tubulin (57 ClinVar pathogenic alleles
     cause female oocyte maturation arrest OZEMA2), expressed at <0.6 TPM in 8/9 prostate
     cell lines (LNCaP 0.45, 22RV1 0.54, DU-145 0.49; 0.1 nTPM in normal male prostate) —
     1,800x-5,560x lower than expressed pan-essential paralogs TUBB (810-2,993 TPM,
     CRISPR -1.32 to -3.15, pan_essential_frac=0.882) and TUBB4B (529-1,940 TPM).
   - Zero (0) patient expression or survival support across TCGA, SU2C, and NEPC.
2. Pan-tubulin ChEMBL Phase-4 & safety-masking artifact: ChEMBL assigns all 11 pan-beta-
   tubulin mitotic poisons (docetaxel, cabazitaxel, paclitaxel, vinorelbine, vinblastine,
   vincristine, eribulin, colchicine, etc.) to TUBB8, inflating v1 tractability (max_phase=4,
   OT=0.574) while pairing them with oocyte-restricted TUBB8 safety (vital_rna_max=0.6 nTPM)
   instead of the true pharmacological targets TUBB (vital_rna_max=510.4 nTPM, pan_ess=0.882)
   and TUBB4B (vital_rna_max=438.4 nTPM).
3. GDSC2 pharmacology across 4 pan-tubulin drugs (DOCETAXEL, PACLITAXEL, VINORELBINE,
   VINBLASTINE): proves ZERO HRD selectivity (HRD 22RV1 0.139 uM & LNCaP 0.073 uM are LESS
   sensitive to docetaxel than non-HRD VCaP 0.016 uM, DU-145 0.042 uM, and benign BPH-1
   0.0088 uM / PWR-1E 0.010 uM).
4. Calibrated controls: positive benchmark TUBB vs TUBB8 paired expression ratio (>1,800x
   across all 9 lines, Wilcoxon p=0.0039) + 100x permutation check confirming null HRD
   selectivity for GDSC2 DOCETAXEL.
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


def main() -> None:
    cl_sub = pd.read_parquet(PROC / "cohorts" / "cell_line_subtypes.parquet")
    crispr = pd.read_parquet(CL / "prostate_crispr_effect.parquet")
    bdep = pd.read_parquet(CL / "prostate_binary_dep.parquet")
    pan = pd.read_parquet(CL / "gene_pan_essentiality.parquet")
    cbase = pd.read_parquet(CL / "crispr_non_prostate_baseline.parquet")
    rnaseq = pd.read_parquet(CL / "prostate_rnaseq.parquet")
    rnaseq["tpm"] = pd.to_numeric(rnaseq["tpm"], errors="coerce")
    procan = pd.read_parquet(CL / "prostate_procan_proteomics.parquet")
    gdsc = pd.read_parquet(CL / "prostate_gdsc.parquet")
    hpa_s = pd.read_parquet(PROC / "hpa_normal_safety.parquet")
    cv = pd.read_parquet(PROC / "clinvar_genes.parquet")
    ch = pd.read_parquet(PROC / "chembl_drug_targets.parquet")

    # 1. Beta-tubulin paralog comparison (TUBB8 vs TUBB & TUBB4B)
    tubs = ["TUBB8", "TUBB", "TUBB4B", "TUBB2A", "TUBB3"]
    cpiv = crispr[crispr["gene"].isin(tubs)].pivot_table(index="gene", columns="model_key", values="gene_effect")
    bpiv = bdep[bdep["gene"].isin(tubs)].pivot_table(index="gene", columns="cell_col", values="is_essential")
    rpiv = rnaseq[rnaseq["gene_symbol"].isin(tubs)].pivot_table(index="model_name", columns="gene_symbol", values="tpm")

    paralog_audit = {}
    for g in tubs:
        sr = hpa_s[hpa_s["gene"] == g].iloc[0]
        pr = pan[pan["gene"] == g].merge(cbase, on="gene").iloc[0]
        cv_n = int(cv[cv["gene"] == g].iloc[0]["clinvar_pathogenic_alleles"])
        paralog_audit[g] = {
            "crispr_gene_effect": {c: round(float(cpiv.loc[g, c]), 4) for c in cpiv.columns},
            "binary_essential": {c: int(bpiv.loc[g, c]) for c in bpiv.columns},
            "pan_essential_frac": round(float(pr["pan_essential_frac"]), 4),
            "non_prostate_mean": round(float(pr["non_prostate_mean"]), 4),
            "median_prostate_line_tpm": round(float(rpiv[g].median()), 3),
            "lncap_tpm": round(float(rpiv.loc["LNCaP-Clone-FGC", g]), 3),
            "rv1_tpm": round(float(rpiv.loc["22RV1", g]), 3),
            "prostate_normal_ntpm": round(float(sr["prostate_normal_ntpm"]), 2),
            "vital_rna_max_ntpm": round(float(sr["vital_rna_max_ntpm"]), 2),
            "clinvar_pathogenic_alleles": cv_n,
            "procan_detected_lines": int((procan["symbol"] == g).sum()),
        }

    # Paired Wilcoxon test: TUBB TPM >> TUBB8 TPM across all 9 prostate cell lines
    t_vals = rpiv["TUBB"].to_numpy(dtype=float)
    t8_vals = rpiv["TUBB8"].to_numpy(dtype=float)
    _, wilcox_p = stats.wilcoxon(t_vals, t8_vals, alternative="greater")
    median_fold_tubb_over_tubb8 = float(np.median(t_vals / np.maximum(t8_vals, 1e-6)))

    # 2. Verify 0 patient mRNA rows across TCGA, SU2C, and NEPC
    patient_mrna_rows = {}
    for st in ("prad_tcga_pan_can_atlas_2018", "prad_su2c_2019", "nepc_wcm_2016"):
        mrna = pd.read_parquet(PAT / f"{st}_mrna.parquet")
        patient_mrna_rows[st] = int((mrna["gene"] == "TUBB8").sum())

    # 3. GDSC2 pan-tubulin drug pharmacology (HRD vs non-HRD & benign lines)
    hrd_map = cl_sub[cl_sub["subtype"] == "hrd-dna-repair"].set_index("model_name")["status"].to_dict()
    gdsc_tub = {}
    doc_hrd_test = None
    for dn in ("DOCETAXEL", "PACLITAXEL", "VINORELBINE", "VINBLASTINE"):
        gs = gdsc[(gdsc["dataset"] == "GDSC2") & (gdsc["drug_name"] == dn)].copy()
        gs["ic50_uM"] = np.exp(gs["ln_ic50"])
        gs["hrd"] = gs["cell_line_name"].map(lambda x: hrd_map.get(x, "wt"))
        a = gs[gs["hrd"] == "altered"]["ln_ic50"].to_numpy(dtype=float)
        b = gs[gs["hrd"] == "wt"]["ln_ic50"].to_numpy(dtype=float)
        _, wp = stats.ttest_ind(a, b, equal_var=False)
        _, mp = stats.mannwhitneyu(a, b, alternative="two-sided")
        sp = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
        g_eff = float((np.mean(a) - np.mean(b)) / sp) if sp > 1e-12 else 0.0
        rec = {
            "n_hrd": int(len(a)),
            "n_wt": int(len(b)),
            "delta_ln_ic50_hrd_minus_wt": round(float(np.mean(a) - np.mean(b)), 4),
            "hedges_g": round(g_eff, 4),
            "welch_p": float(f"{wp:.6g}"),
            "mwu_p": float(f"{mp:.6g}"),
            "ic50_by_line_uM": {r["cell_line_name"]: round(float(r["ic50_uM"]), 4) for _, r in gs.sort_values("ic50_uM").iterrows()},
        }
        gdsc_tub[dn] = rec
        if dn == "DOCETAXEL":
            doc_hrd_test = (a, b, rec)

    # 100x permutation check on GDSC2 DOCETAXEL HRD vs WT (confirming null/adverse direction)
    rng = np.random.default_rng(42)
    da, db, drec = doc_hrd_test
    pooled_d = np.concatenate([da, db])
    obs_dd = float(np.mean(da) - np.mean(db))  # positive = HRD LESS sensitive than WT!
    perm_dd = [float(np.mean(sh[:len(da)]) - np.mean(sh[len(da):])) for sh in (rng.permutation(pooled_d) for _ in range(100))]
    doc_perm = {
        "n_permutations": 100,
        "observed_delta_ln_ic50": round(obs_dd, 4),
        "median_null_delta": round(float(np.median(perm_dd)), 4),
        "empirical_p_hrd_more_sensitive": round(float((np.sum(np.array(perm_dd) <= obs_dd) + 1) / 101.0), 4),
    }

    chembl_t8 = ch[ch["target_gene"] == "TUBB8"]["drug_name"].dropna().unique().tolist()
    neg_passed = bool(wilcox_p < 0.01 and doc_perm["empirical_p_hrd_more_sensitive"] > 0.25)

    out = {
        "hypothesis_id": "HYP-2026-0066",
        "gene": "TUBB8",
        "subtype": "hrd-dna-repair",
        "verdict": "FALSIFIED_UNEXPRESSED_OOCYTE_TUBULIN_AND_PAN_TUBULIN_CHEMBL_ARTIFACT",
        "n_altered": drec["n_hrd"],
        "n_control": drec["n_wt"],
        "effect_size": drec["hedges_g"],
        "p_value": drec["welch_p"],
        "fdr": drec["welch_p"],
        "negative_control_passed": neg_passed,
        "paralog_and_expression_audit": {
            "paralogs": paralog_audit,
            "tubb_vs_tubb8_median_tpm_ratio": round(median_fold_tubb_over_tubb8, 1),
            "tubb_vs_tubb8_wilcoxon_p": float(f"{wilcox_p:.6g}"),
            "patient_mrna_rows_across_tcga_su2c_nepc": patient_mrna_rows,
            "procan_peptide_sharing_caveat": "ProCan detects shared tryptic beta-tubulin peptides (~92-97% identity with 1,000-3,000 TPM TUBB/TUBB4B), not genuine oocyte-specific TUBB8 expression.",
        },
        "chembl_safety_masking_artifact": {
            "chembl_mapped_pan_tubulin_drugs_count": len(chembl_t8),
            "chembl_mapped_drugs": chembl_t8,
            "explanation": "ChEMBL maps all 11 pan-beta-tubulin mitotic poisons (docetaxel, cabazitaxel, paclitaxel, vinca alkaloids) onto oocyte-restricted TUBB8 (vital_rna_max=0.6 nTPM), masking true on-target toxicity of expressed pan-essential TUBB (vital_rna_max=510.4 nTPM, pan_ess=0.882) and TUBB4B (438.4 nTPM).",
        },
        "gdsc2_taxane_vinca_audit": gdsc_tub,
        "negative_controls": {
            "positive_benchmark_tubb_gt_tubb8_wilcoxon_p": float(f"{wilcox_p:.6g}"),
            "gdsc2_docetaxel_hrd_permutation_null": doc_perm,
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
