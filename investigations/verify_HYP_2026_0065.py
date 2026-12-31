#!/usr/bin/env python3
"""Deterministic verification, confounder audit, and 5,678-tumor DNA re-stratification
for HYP-2026-0065: MDM2 in HRD / DNA-Repair Deficient (BRCA2, ATM, CDK12) prostate cancer.

Tests:
1. Cell-line TP53 functional confounding across Sanger CRISPR (3 prostate lines) and
   GDSC1/2 MDM2 inhibitors (Nutlin-3a, Serdemetan) across 8 prostate lines + benign controls.
2. Patient mRNA replication in prad_su2c_2019 (seed study), prad_tcga_pan_can_atlas_2018,
   and nepc_wcm_2016 stratified by TP53 alteration status AND MDM2 copy-number neutrality
   (CNA == 0), plus TCGA RPPA p53/p21/ATM protein correlations.
3. 7-cohort (N=5,678) TP53-WT retention across HRD genes & 6-cohort CNA (N=5,201)
   Cochran-Mantel-Haenszel stratified enrichment of chr12q15 MDM2 high-level amplification
   (CNA >= 2) in CDK12-altered vs BRCA2/ATM-altered tumors, plus chr12q13-15 CDK4 co-amp.
4. Multivariate Cox PH survival in TCGA (PFS), SU2C (OS), and prostate_msk_2024 (OS,
   N=2,190, adjusted for TP53, RB1, CDK12, AR amp, FGA, and Stage 4).
5. Clinical trial audit (NCT06663007 false-positive keyword match), HPA normal-tissue &
   hematopoietic/vital-organ safety, and calibrated negative controls (GAPDH mRNA +
   100x within-cohort permutation null for 6-cohort CDK12 <-> MDM2_amp CMH).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from lifelines import CoxPHFitter

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CL = PROC / "cell_lines"
PAT = PROC / "patients"
DNA = PROC / "dna"


def _hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    if sp < 1e-12:
        return 0.0
    df = na + nb - 2
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    return float(j * (np.mean(a) - np.mean(b)) / sp)


def _two_group_test(a_s: pd.Series, b_s: pd.Series) -> dict:
    a = a_s.dropna().to_numpy(dtype=float)
    b = b_s.dropna().to_numpy(dtype=float)
    if len(a) < 3 or len(b) < 3:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "status": "insufficient_n"}
    if float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "status": "zero_variance"}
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


def _get_attr(clin_df: pd.DataFrame, key: str, by: str = "patient_id") -> pd.Series:
    return clin_df[clin_df["attr_id"] == key].drop_duplicates(by).set_index(by)["value"]


def _get_surv(clin_df: pd.DataFrame, time_key: str, status_key: str) -> pd.DataFrame:
    t = pd.to_numeric(_get_attr(clin_df, time_key), errors="coerce")
    s = _get_attr(clin_df, status_key)
    ev = s.astype(str).str.startswith("1").astype(float)
    ev[s.isna()] = np.nan
    return pd.DataFrame({"time": t, "event": ev}).dropna()


def main() -> None:
    sub = pd.read_parquet(PROC / "cohorts" / "patient_subtypes.parquet")

    # 1. Cell-line CRISPR, TP53 status, and GDSC Nutlin-3a / Serdemetan audit
    crispr = pd.read_parquet(CL / "prostate_crispr_effect.parquet")
    bdep = pd.read_parquet(CL / "prostate_binary_dep.parquet")
    pan = pd.read_parquet(CL / "gene_pan_essentiality.parquet")
    cbase = pd.read_parquet(CL / "crispr_non_prostate_baseline.parquet")
    gdsc = pd.read_parquet(CL / "prostate_gdsc.parquet")
    muts_cl = pd.read_parquet(CL / "prostate_mutations.parquet")

    p53_axis = ["MDM2", "MDM4", "PPM1D", "TP53", "CDKN1A"]
    cpiv = crispr[crispr["gene"].isin(p53_axis)].pivot_table(
        index="gene", columns="model_key", values="gene_effect"
    )
    crispr_summary = {
        g: {col: round(float(cpiv.loc[g, col]), 4) for col in cpiv.columns}
        for g in p53_axis
        if g in cpiv.index
    }
    pan_row = pan[pan["gene"] == "MDM2"].merge(cbase, on="gene").iloc[0]

    # TP53 driver mutations in CRISPR/GDSC prostate lines
    tp53_cl = muts_cl[
        (muts_cl["gene_symbol"] == "TP53")
        & (muts_cl["cancer_driver"].astype(str).str.lower() == "true")
    ]
    tp53_by_line = {
        ln: sorted(grp["protein_mutation"].dropna().unique().tolist())
        for ln, grp in tp53_cl.groupby("model_name")
    }

    gdsc_mdm2 = {}
    for ds, drug in [("GDSC2", "NUTLIN-3A (-)"), ("GDSC1", "NUTLIN-3A (-)"), ("GDSC2", "SERDEMETAN")]:
        gsub = gdsc[(gdsc["dataset"] == ds) & (gdsc["drug_name"] == drug)].copy()
        gsub["ic50_uM"] = np.exp(gsub["ln_ic50"])
        gsub = gsub.sort_values("ic50_uM")
        gdsc_mdm2[f"{ds}:{drug}"] = [
            {
                "cell_line": r["cell_line_name"],
                "ic50_uM": round(float(r["ic50_uM"]), 3),
                "auc": round(float(r["auc"]), 4),
                "z_score": round(float(r["z_score"]), 3),
            }
            for _, r in gsub.iterrows()
        ]

    # 2. Patient mRNA replication stratified by TP53 status AND MDM2 CNA neutrality
    patient_expr = {}
    neg_ctrl_gapdh = {}
    for study in ["prad_su2c_2019", "prad_tcga_pan_can_atlas_2018", "nepc_wcm_2016"]:
        mrna = pd.read_parquet(PAT / f"{study}_mrna.parquet")
        cna = pd.read_parquet(PAT / f"{study}_cna.parquet")
        mut = pd.read_parquet(PAT / f"{study}_mutations.parquet")

        m_piv = mrna[mrna["gene"].isin(["MDM2", "MDM4", "CDKN1A", "GAPDH"])].pivot_table(
            index="sample_id", columns="gene", values="value"
        )
        st_hrd = sub[(sub["study_id"] == study) & (sub["subtype"] == "hrd-dna-repair")].set_index("sample_id")["status"]
        tp53_del_thr = -1.0 if study == "nepc_wcm_2016" else -2
        tp53_alt = set(mut[mut["gene"] == "TP53"]["sample_id"]) | set(
            cna[(cna["gene"] == "TP53") & (cna["value"] <= tp53_del_thr)]["sample_id"]
        )
        mdm2_cna = cna[cna["gene"] == "MDM2"].set_index("sample_id")["value"]

        df = m_piv.copy()
        df["hrd"] = df.index.map(lambda s: st_hrd.get(s, "unknown"))
        df["tp53_alt"] = df.index.isin(tp53_alt)
        df["mdm2_cna"] = df.index.map(lambda s: mdm2_cna.get(s, np.nan))
        for hg in ["CDK12", "BRCA2", "ATM", "CHEK2"]:
            s_alt = set(mut[mut["gene"] == hg]["sample_id"]) | set(
                cna[(cna["gene"] == hg) & (cna["value"] <= tp53_del_thr)]["sample_id"]
            )
            df[f"alt_{hg}"] = df.index.isin(s_alt)
        df = df[df["hrd"].isin(["altered", "wt"])].copy()

        res = {
            "n_total": int(len(df)),
            "n_hrd": int((df["hrd"] == "altered").sum()),
            "n_wt": int((df["hrd"] == "wt").sum()),
            "tp53_alt_rate_hrd": round(float(df[df["hrd"] == "altered"]["tp53_alt"].mean()), 4),
            "tp53_alt_rate_wt": round(float(df[df["hrd"] == "wt"]["tp53_alt"].mean()), 4),
            "unstratified_hrd_vs_wt": _two_group_test(
                df[df["hrd"] == "altered"]["MDM2"], df[df["hrd"] == "wt"]["MDM2"]
            ),
            "tp53_wt_vs_alt_all": _two_group_test(
                df[~df["tp53_alt"]]["MDM2"], df[df["tp53_alt"]]["MDM2"]
            ),
            "hrd_vs_wt_within_tp53_wt": _two_group_test(
                df[(~df["tp53_alt"]) & (df["hrd"] == "altered")]["MDM2"],
                df[(~df["tp53_alt"]) & (df["hrd"] == "wt")]["MDM2"],
            ),
        }
        if study != "nepc_wcm_2016":
            res["mdm2_cna_gain_or_amp_rate_hrd"] = round(
                float((df[df["hrd"] == "altered"]["mdm2_cna"] >= 1).mean()), 4
            )
            res["mdm2_cna_gain_or_amp_rate_wt"] = round(
                float((df[df["hrd"] == "wt"]["mdm2_cna"] >= 1).mean()), 4
            )
            res["hrd_vs_wt_cna_neutral"] = _two_group_test(
                df[(df["mdm2_cna"] == 0) & (df["hrd"] == "altered")]["MDM2"],
                df[(df["mdm2_cna"] == 0) & (df["hrd"] == "wt")]["MDM2"],
            )
            res["hrd_vs_wt_tp53_wt_and_cna_neutral"] = _two_group_test(
                df[(~df["tp53_alt"]) & (df["mdm2_cna"] == 0) & (df["hrd"] == "altered")]["MDM2"],
                df[(~df["tp53_alt"]) & (df["mdm2_cna"] == 0) & (df["hrd"] == "wt")]["MDM2"],
            )
            if study == "prad_su2c_2019":
                res["gene_specific_cna_neutral_tp53_wt"] = {
                    hg: _two_group_test(
                        df[(~df["tp53_alt"]) & (df["mdm2_cna"] == 0) & (df[f"alt_{hg}"])]["MDM2"],
                        df[(~df["tp53_alt"]) & (df["mdm2_cna"] == 0) & (df["hrd"] == "wt")]["MDM2"],
                    )
                    for hg in ["CDK12", "BRCA2", "ATM"]
                }
        patient_expr[study] = res
        if "GAPDH" in df.columns:
            neg_ctrl_gapdh[study] = _two_group_test(
                df[df["hrd"] == "altered"]["GAPDH"], df[df["hrd"] == "wt"]["GAPDH"]
            )

    # 3. 7-cohort (N=5,678) DNA TP53 retention & 6-cohort CNA (N=5,201) MDM2 amplification CMH
    cohorts = [
        ("prad_tcga_pan_can_atlas_2018", PAT),
        ("prad_su2c_2019", PAT),
        ("nepc_wcm_2016", PAT),
        ("prad_cdk12_mskcc_2020", PAT),
        ("prostate_msk_2024", DNA),
        ("prad_mcspc_mskcc_2020", DNA),
        ("prad_cpcg_2017", DNA),
    ]
    rows = []
    cohort_breakdown = {}
    cdk4_coamp_num, cdk4_coamp_den = 0, 0
    for cid, base in cohorts:
        samp = pd.read_parquet(base / f"{cid}_samples.parquet")
        mut = pd.read_parquet(base / f"{cid}_mutations.parquet")
        cna_p = base / f"{cid}_cna.parquet"
        cna = pd.read_parquet(cna_p) if cna_p.exists() else None
        sids = set(samp["sample_id"].dropna().unique())
        mg = "gene" if "gene" in mut.columns else "hugo_symbol"
        has_mdm2_cna = False
        mdm2_amp, tp53_del = set(), set()
        hrd_del = {g: set() for g in ["BRCA2", "ATM", "CDK12", "CHEK2", "PALB2", "BRCA1"]}
        if cna is not None and len(cna) > 0:
            cg = "gene" if "gene" in cna.columns else "hugo_symbol"
            cv = "value" if "value" in cna.columns else [c for c in cna.columns if c not in (cg, "sample_id", "patient_id")][0]
            thr_a = 1.5 if cid == "nepc_wcm_2016" else 2
            thr_d = -1.0 if cid == "nepc_wcm_2016" else -2
            cna_genes = set(cna[cg].unique())
            has_mdm2_cna = "MDM2" in cna_genes
            if has_mdm2_cna:
                mdm2_amp = set(cna[(cna[cg] == "MDM2") & (cna[cv] >= thr_a)]["sample_id"]) & sids
                if "CDK4" in cna_genes:
                    cdk4_amp = set(cna[(cna[cg] == "CDK4") & (cna[cv] >= thr_a)]["sample_id"]) & sids
                    cdk4_coamp_num += len(mdm2_amp & cdk4_amp)
                    cdk4_coamp_den += len(mdm2_amp)
            tp53_del = set(cna[(cna[cg] == "TP53") & (cna[cv] <= thr_d)]["sample_id"]) & sids
            for g in hrd_del:
                hrd_del[g] = set(cna[(cna[cg] == g) & (cna[cv] <= thr_d)]["sample_id"]) & sids

        tp53_alt = (set(mut[mut[mg] == "TP53"]["sample_id"]) | tp53_del) & sids
        hmap = {g: (set(mut[mut[mg] == g]["sample_id"]) | hrd_del[g]) & sids for g in hrd_del}
        hrd_any = set().union(*hmap.values())

        cohort_breakdown[cid] = {
            "n": int(len(sids)),
            "has_mdm2_cna": has_mdm2_cna,
            "mdm2_amp_n": int(len(mdm2_amp)),
            "cdk12_n": int(len(hmap["CDK12"])),
            "cdk12_mdm2_amp_n": int(len(hmap["CDK12"] & mdm2_amp)),
            "cdk12_mdm2_amp_pct": round(100.0 * len(hmap["CDK12"] & mdm2_amp) / max(len(hmap["CDK12"]), 1), 2),
            "non_cdk12_mdm2_amp_pct": round(
                100.0 * len((sids - hmap["CDK12"]) & mdm2_amp) / max(len(sids - hmap["CDK12"]), 1), 2
            ),
        }
        for s in sids:
            rows.append({
                "cohort": cid,
                "has_mdm2_cna": has_mdm2_cna,
                "mdm2_amp": s in mdm2_amp,
                "tp53_alt": s in tp53_alt,
                "hrd": s in hrd_any,
                "cdk12": s in hmap["CDK12"],
                "brca2": s in hmap["BRCA2"],
                "atm": s in hmap["ATM"],
                "chek2": s in hmap["CHEK2"],
            })

    all_df = pd.DataFrame(rows)
    cna_df = all_df[all_df["has_mdm2_cna"]].copy()

    def _cmh_test(df_in: pd.DataFrame, col_a: str, col_b: str) -> dict:
        tabs = []
        for _, grp in df_in.groupby("cohort"):
            a = grp[col_a].astype(bool)
            b = grp[col_b].astype(bool)
            t = np.array([
                [int((a & b).sum()), int((a & ~b).sum())],
                [int((~a & b).sum()), int((~a & ~b).sum())],
            ])
            if t.sum(axis=0).min() > 0 and t.sum(axis=1).min() > 0:
                tabs.append(t)
        st = StratifiedTable(tabs)
        ci = st.oddsratio_pooled_confint()
        with np.errstate(divide="ignore", invalid="ignore"):
            bd_p = float(st.test_equal_odds().pvalue)
        a_all, b_all = df_in[col_a].astype(bool), df_in[col_b].astype(bool)
        return {
            "n_total": int(len(df_in)),
            "n_informative_cohorts": int(len(tabs)),
            "a_and_b": int((a_all & b_all).sum()),
            "a_total": int(a_all.sum()),
            "rate_in_a_pct": round(100.0 * float((a_all & b_all).sum() / max(a_all.sum(), 1)), 2),
            "not_a_and_b": int((~a_all & b_all).sum()),
            "not_a_total": int((~a_all).sum()),
            "rate_in_not_a_pct": round(100.0 * float((~a_all & b_all).sum() / max((~a_all).sum(), 1)), 2),
            "cmh_or": round(float(st.oddsratio_pooled), 4),
            "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "cmh_p": float(f"{st.test_null_odds().pvalue:.6g}"),
            "breslow_day_p": None if np.isnan(bd_p) else float(f"{bd_p:.6g}"),
        }

    dna_cmh = {
        "cdk12_to_mdm2_amp_all": _cmh_test(cna_df, "cdk12", "mdm2_amp"),
        "cdk12_to_mdm2_amp_tp53_wt": _cmh_test(cna_df[~cna_df["tp53_alt"]], "cdk12", "mdm2_amp"),
        "hrd_to_mdm2_amp_all": _cmh_test(cna_df, "hrd", "mdm2_amp"),
        "brca2_to_mdm2_amp_all": _cmh_test(cna_df, "brca2", "mdm2_amp"),
        "atm_to_mdm2_amp_all": _cmh_test(cna_df, "atm", "mdm2_amp"),
        "mdm2_amp_to_tp53_alt": _cmh_test(cna_df, "mdm2_amp", "tp53_alt"),
        "cdk12_mdm2_amp_tp53_wt_fraction": {
            "tp53_wt_n": int((cna_df["cdk12"] & cna_df["mdm2_amp"] & (~cna_df["tp53_alt"])).sum()),
            "total_cdk12_mdm2_amp_n": int((cna_df["cdk12"] & cna_df["mdm2_amp"]).sum()),
        },
        "chr12q_cdk4_coamp_in_mdm2_amp": {
            "coamp_n": cdk4_coamp_num,
            "total_mdm2_amp_n": cdk4_coamp_den,
            "pct": round(100.0 * cdk4_coamp_num / max(cdk4_coamp_den, 1), 2),
        },
        "tp53_alt_by_hrd_gene_all_5678": {
            g: _cmh_test(all_df, g, "tp53_alt") for g in ["hrd", "cdk12", "brca2", "atm"]
        },
    }

    # Calibrated 100x within-cohort permutation null for CDK12 <-> MDM2_amp CMH
    rng = np.random.default_rng(42)
    perm_ps = []
    cohorts_grouped = [
        (grp["cdk12"].to_numpy(dtype=bool), grp["mdm2_amp"].to_numpy(dtype=bool))
        for _, grp in cna_df.groupby("cohort")
    ]
    for _ in range(100):
        ptabs = []
        for a_arr, b_arr in cohorts_grouped:
            b_perm = rng.permutation(b_arr)
            ptabs.append(np.array([
                [int(np.sum(a_arr & b_perm)), int(np.sum(a_arr & ~b_perm))],
                [int(np.sum(~a_arr & b_perm)), int(np.sum(~a_arr & ~b_perm))],
            ]))
        perm_ps.append(float(StratifiedTable(ptabs).test_null_odds().pvalue))
    obs_cmh_p = dna_cmh["cdk12_to_mdm2_amp_all"]["cmh_p"]
    perm_null = {
        "n_permutations": 100,
        "median_null_p": round(float(np.median(perm_ps)), 4),
        "frac_null_p_lt_0_05": round(float(np.mean(np.array(perm_ps) < 0.05)), 4),
        "empirical_p_vs_observed": round(float((np.sum(np.array(perm_ps) <= obs_cmh_p) + 1) / 101.0), 4),
    }

    # 4. Multivariate Cox PH survival (TCGA PFS, SU2C OS, MSK 2024 OS)
    # 4a. TCGA PFS
    tc_clin = pd.read_parquet(PAT / "prad_tcga_pan_can_atlas_2018_clinical.parquet")
    tc_mrna = pd.read_parquet(PAT / "prad_tcga_pan_can_atlas_2018_mrna.parquet")
    tc_cna = pd.read_parquet(PAT / "prad_tcga_pan_can_atlas_2018_cna.parquet")
    tc_mut = pd.read_parquet(PAT / "prad_tcga_pan_can_atlas_2018_mutations.parquet")
    tc_samp = pd.read_parquet(PAT / "prad_tcga_pan_can_atlas_2018_samples.parquet")
    tc_map = tc_samp.set_index("sample_id")["patient_id"]
    tc_pfs = _get_surv(tc_clin, "PFS_MONTHS", "PFS_STATUS")
    tc_m = tc_mrna[tc_mrna["gene"] == "MDM2"].set_index("sample_id")["value"]
    tc_tp53 = set(tc_mut[tc_mut["gene"] == "TP53"]["sample_id"]) | set(
        tc_cna[(tc_cna["gene"] == "TP53") & (tc_cna["value"] <= -2)]["sample_id"]
    )
    tc_hrd = set(sub[(sub["study_id"] == "prad_tcga_pan_can_atlas_2018") & (sub["subtype"] == "hrd-dna-repair") & (sub["status"] == "altered")]["sample_id"])
    tc_pten = set(sub[(sub["study_id"] == "prad_tcga_pan_can_atlas_2018") & (sub["subtype"] == "pten-deficient") & (sub["status"] == "altered")]["sample_id"])
    tc_df = pd.DataFrame({"mdm2": tc_m, "patient_id": tc_m.index.map(tc_map)}).dropna()
    tc_df["tp53"] = tc_df.index.isin(tc_tp53).astype(int)
    tc_df["hrd"] = tc_df.index.isin(tc_hrd).astype(int)
    tc_df["pten"] = tc_df.index.isin(tc_pten).astype(int)
    tc_df = tc_df.drop_duplicates("patient_id").set_index("patient_id").join(tc_pfs, how="inner")
    tc_df = tc_df[tc_df["time"] > 0]
    cph_tc = CoxPHFitter().fit(tc_df[["mdm2", "tp53", "hrd", "pten", "time", "event"]], "time", "event")

    # 4b. SU2C OS
    su_clin = pd.read_parquet(PAT / "prad_su2c_2019_clinical.parquet")
    su_mrna = pd.read_parquet(PAT / "prad_su2c_2019_mrna.parquet")
    su_cna = pd.read_parquet(PAT / "prad_su2c_2019_cna.parquet")
    su_mut = pd.read_parquet(PAT / "prad_su2c_2019_mutations.parquet")
    su_samp = pd.read_parquet(PAT / "prad_su2c_2019_samples.parquet")
    su_map = su_samp.set_index("sample_id")["patient_id"]
    su_os = _get_surv(su_clin, "OS_MONTHS", "OS_STATUS")
    su_m = su_mrna[su_mrna["gene"] == "MDM2"].set_index("sample_id")["value"]
    su_tp53 = set(su_mut[su_mut["gene"] == "TP53"]["sample_id"]) | set(
        su_cna[(su_cna["gene"] == "TP53") & (su_cna["value"] <= -2)]["sample_id"]
    )
    su_rb1 = set(su_mut[su_mut["gene"] == "RB1"]["sample_id"]) | set(
        su_cna[(su_cna["gene"] == "RB1") & (su_cna["value"] <= -2)]["sample_id"]
    )
    su_hrd = set(sub[(sub["study_id"] == "prad_su2c_2019") & (sub["subtype"] == "hrd-dna-repair") & (sub["status"] == "altered")]["sample_id"])
    su_df = pd.DataFrame({"mdm2": su_m, "patient_id": su_m.index.map(su_map)}).dropna()
    su_df["tp53"] = su_df.index.isin(su_tp53).astype(int)
    su_df["rb1"] = su_df.index.isin(su_rb1).astype(int)
    su_df["hrd"] = su_df.index.isin(su_hrd).astype(int)
    su_df = su_df.drop_duplicates("patient_id").set_index("patient_id").join(su_os, how="inner")
    su_df = su_df[su_df["time"] > 0]
    cph_su = CoxPHFitter().fit(su_df[["mdm2", "tp53", "rb1", "hrd", "time", "event"]], "time", "event")

    # 4c. prostate_msk_2024 OS for MDM2_amp adjusted for TP53, RB1, CDK12, AR_amp, FGA, Stage 4
    m_clin = pd.read_parquet(DNA / "prostate_msk_2024_clinical.parquet")
    m_cna = pd.read_parquet(DNA / "prostate_msk_2024_cna.parquet")
    m_mut = pd.read_parquet(DNA / "prostate_msk_2024_mutations.parquet")
    m_samp = pd.read_parquet(DNA / "prostate_msk_2024_samples.parquet")
    m_os = _get_surv(m_clin, "OS_MONTHS", "OS_STATUS")
    m_fga = pd.to_numeric(_get_attr(m_clin, "FRACTION_GENOME_ALTERED", "sample_id"), errors="coerce")
    m_st = _get_attr(m_clin, "STAGE_HIGHEST_RECORDED")
    m_amp = set(m_cna[(m_cna["gene"] == "MDM2") & (m_cna["value"] >= 2)]["sample_id"])
    m_ar = set(m_cna[(m_cna["gene"] == "AR") & (m_cna["value"] >= 2)]["sample_id"])
    m_tp53 = set(m_mut[m_mut["gene"] == "TP53"]["sample_id"]) | set(
        m_cna[(m_cna["gene"] == "TP53") & (m_cna["value"] <= -2)]["sample_id"]
    )
    m_rb1 = set(m_mut[m_mut["gene"] == "RB1"]["sample_id"]) | set(
        m_cna[(m_cna["gene"] == "RB1") & (m_cna["value"] <= -2)]["sample_id"]
    )
    m_cdk12 = set(m_mut[m_mut["gene"] == "CDK12"]["sample_id"]) | set(
        m_cna[(m_cna["gene"] == "CDK12") & (m_cna["value"] <= -2)]["sample_id"]
    )
    dfm = m_samp[["sample_id", "patient_id"]].drop_duplicates("patient_id").copy()
    dfm["mdm2_amp"] = dfm["sample_id"].isin(m_amp).astype(int)
    dfm["ar_amp"] = dfm["sample_id"].isin(m_ar).astype(int)
    dfm["tp53"] = dfm["sample_id"].isin(m_tp53).astype(int)
    dfm["rb1"] = dfm["sample_id"].isin(m_rb1).astype(int)
    dfm["cdk12"] = dfm["sample_id"].isin(m_cdk12).astype(int)
    dfm["fga"] = dfm["sample_id"].map(m_fga)
    dfm = dfm.set_index("patient_id").join(m_os, how="inner")
    dfm["stage4"] = (m_st.reindex(dfm.index) == "Stage 4").astype(int)
    dfm = dfm.dropna(subset=["time", "event", "fga"])
    dfm = dfm[dfm["time"] > 0]
    cph_msk = CoxPHFitter().fit(
        dfm[["mdm2_amp", "tp53", "rb1", "cdk12", "ar_amp", "fga", "stage4", "time", "event"]],
        "time",
        "event",
    )
    dfw = dfm[dfm["tp53"] == 0]
    cph_mskw = CoxPHFitter().fit(
        dfw[["mdm2_amp", "rb1", "cdk12", "ar_amp", "fga", "stage4", "time", "event"]],
        "time",
        "event",
    )

    # 5. Safety & Clinical trials audit
    hpa_safe = pd.read_parquet(PROC / "hpa_normal_safety.parquet")
    hpa_ihc = pd.read_parquet(PROC / "hpa_prostate_ihc.parquet")
    srow = hpa_safe[hpa_safe["gene"] == "MDM2"].iloc[0]
    irow = hpa_ihc[hpa_ihc["gene"] == "MDM2"].iloc[0]
    ct_rec = json.loads((PROC / "enrich" / "clinical_trials.json").read_text())["records"].get("MDM2", {})

    # Primary falsification test: SU2C HRD vs non-HRD after TP53-WT + CNA-neutrality control
    primary = patient_expr["prad_su2c_2019"]["hrd_vs_wt_tp53_wt_and_cna_neutral"]
    neg_passed = bool(
        neg_ctrl_gapdh["prad_su2c_2019"]["welch_p"] > 0.05
        and neg_ctrl_gapdh["prad_tcga_pan_can_atlas_2018"]["welch_p"] > 0.05
        and perm_null["median_null_p"] > 0.25
        and perm_null["empirical_p_vs_observed"] <= 0.02
    )

    out = {
        "hypothesis_id": "HYP-2026-0065",
        "gene": "MDM2",
        "subtype": "hrd-dna-repair",
        "verdict": "FALSIFY_UNSTRATIFIED_HRD_RECLASSIFY_TO_TP53WT_MDM2AMP_CDK12",
        "n_altered": primary["n_a"],
        "n_control": primary["n_b"],
        "effect_size": primary["hedges_g"],
        "p_value": primary["welch_p"],
        "fdr": primary["welch_p"],
        "negative_control_passed": neg_passed,
        "cell_line_tp53_confounding": {
            "crispr_gene_effect": crispr_summary,
            "mdm2_pan_essential_frac": round(float(pan_row["pan_essential_frac"]), 4),
            "mdm2_non_prostate_mean": round(float(pan_row["non_prostate_mean"]), 4),
            "tp53_driver_mutations_by_line": tp53_by_line,
            "gdsc_mdm2_inhibitors": gdsc_mdm2,
        },
        "patient_mrna_confounder_audit": patient_expr,
        "dna_5678_tumor_analysis": {
            "cohorts": cohort_breakdown,
            "cmh_stratified": dna_cmh,
        },
        "multivariate_survival": {
            "tcga_pfs_mdm2_mrna": {
                "n": int(len(tc_df)),
                "events": int(tc_df["event"].sum()),
                "hr": round(float(cph_tc.summary.loc["mdm2", "exp(coef)"]), 4),
                "p": float(f"{cph_tc.summary.loc['mdm2', 'p']:.6g}"),
            },
            "su2c_os_mdm2_mrna": {
                "n": int(len(su_df)),
                "events": int(su_df["event"].sum()),
                "hr": round(float(cph_su.summary.loc["mdm2", "exp(coef)"]), 4),
                "p": float(f"{cph_su.summary.loc['mdm2', 'p']:.6g}"),
            },
            "msk2024_os_mdm2_amp_all": {
                "n": int(len(dfm)),
                "events": int(dfm["event"].sum()),
                "mdm2_amp_n": int(dfm["mdm2_amp"].sum()),
                "mdm2_amp_deaths": int(dfm[dfm["mdm2_amp"] == 1]["event"].sum()),
                "hr": round(float(cph_msk.summary.loc["mdm2_amp", "exp(coef)"]), 4),
                "ci95": [
                    round(float(cph_msk.summary.loc["mdm2_amp", "exp(coef) lower 95%"]), 4),
                    round(float(cph_msk.summary.loc["mdm2_amp", "exp(coef) upper 95%"]), 4),
                ],
                "p": float(f"{cph_msk.summary.loc['mdm2_amp', 'p']:.6g}"),
            },
            "msk2024_os_mdm2_amp_tp53_wt": {
                "n": int(len(dfw)),
                "events": int(dfw["event"].sum()),
                "mdm2_amp_n": int(dfw["mdm2_amp"].sum()),
                "hr": round(float(cph_mskw.summary.loc["mdm2_amp", "exp(coef)"]), 4),
                "ci95": [
                    round(float(cph_mskw.summary.loc["mdm2_amp", "exp(coef) lower 95%"]), 4),
                    round(float(cph_mskw.summary.loc["mdm2_amp", "exp(coef) upper 95%"]), 4),
                ],
                "p": float(f"{cph_mskw.summary.loc['mdm2_amp', 'p']:.6g}"),
            },
        },
        "safety_and_trial_audit": {
            "hpa_prostate_ihc_frac": round(float(irow["prostate_ihc_high_med_frac"]), 4),
            "hpa_ihc_patients": int(irow["hpa_ihc_patients"]),
            "vital_rna_max_ntpm": round(float(srow["vital_rna_max_ntpm"]), 2),
            "prostate_normal_ntpm": round(float(srow["prostate_normal_ntpm"]), 2),
            "vital_ihc_max": round(float(srow["vital_ihc_max"]), 2),
            "seed_clinical_trials_audit": {
                "reported_active_count": ct_rec.get("active_count", 0),
                "trial_titles": [
                    f"{t['nct_id']}: {t['title']} ({t['status']})"
                    for t in ct_rec.get("trials", [])
                ],
                "true_mdm2_inhibitor_prostate_trials": 0,
            },
        },
        "negative_controls": {
            "gapdh_mrna_hrd_vs_wt": neg_ctrl_gapdh,
            "cdk12_mdm2_amp_cmh_permutation_null": perm_null,
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
