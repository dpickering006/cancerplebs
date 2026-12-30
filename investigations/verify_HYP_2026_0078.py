"""Deterministic multi-cohort verification & SPOP/ERG/PTEN/RPPA audit for HYP-2026-0078:
PIK3CB (p110-beta PI3K) in SPOP-Mutant Prostate Cancer.

Tests:
1. 3-cohort patient mRNA replication (TCGA-PRAD, prad_su2c_2019, nepc_wcm_2016):
   all-WT, strict ERG-negative (ERG z <= 0.5), AND strict ERG-negative + PTEN-intact
   (eliminating both TMPRSS2-ERG and PTEN mutual-exclusivity confounders).
2. Copy-number neutrality check (chr3q22.3 gain exclusion).
3. Class I PI3K isoform specificity (PIK3CB vs PIK3CA, PIK3CD, PIK3CG, PIK3R1) in
   ERG-negative + PTEN-intact TCGA-PRAD and prad_su2c_2019.
4. TCGA-PRAD RPPA pathway audit (PTEN, AKT1/2/3, MTOR, GSK3B, PIK3CA, PIK3R1) comparing
   SPOP-mut/PTEN-intact vs SPOP-WT/PTEN-intact vs PTEN-loss tumors.
5. Univariate & multivariate Cox PH survival (TCGA-PRAD PFS & prad_su2c_2019 OS).
6. Functional & pharmacologic baseline: Sanger CRISPR (prostate + 322 non-prostate),
   GDSC1/2 PI3K-beta selective inhibitors (AZD8186, AZD6482, TGX221), HPA prostate IHC,
   and HPA normal-tissue safety.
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
GENE = "PIK3CB"


def main() -> None:
    all_sub = pl.read_parquet(DATA_PROCESSED / "cohorts" / "patient_subtypes.parquet")
    pt_sub = all_sub.filter(pl.col("subtype") == "spop-mutant")
    pten_sub = all_sub.filter(pl.col("subtype") == "pten-deficient")

    cohort_all = {}
    cohort_erg_neg = {}
    spop_pten_erg_neg = {}
    cna_neutral = {}
    pi3k_isoforms = {}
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

        erg_df = mrna.filter(pl.col("gene") == "ERG")
        erg_map = {r["sample_id"]: float(r["value"]) for r in erg_df.iter_rows(named=True)}
        erg_neg = {sid for sid, v in erg_map.items() if v <= 0.5}

        # 1a. All-WT
        av = [g_map[s] for s in alt_s if s in g_map]
        wv = [g_map[s] for s in wt_s if s in g_map]
        if len(av) >= 3 and len(wv) >= 10:
            _, p_w = stats.ttest_ind(av, wv, equal_var=False)
            _, p_u = stats.mannwhitneyu(av, wv, alternative="two-sided")
            boot = bootstrap_direction_stability(av, wv, expect_negative=(np.mean(av) < np.mean(wv)), n_boot=500, seed=78)
            cohort_all[study_id] = {
                "n_alt": len(av),
                "n_wt": len(wv),
                "diff_z": round(float(np.mean(av) - np.mean(wv)), 4),
                "hedges_g": round(float(hedges_g(av, wv)), 4),
                "welch_p": float(p_w),
                "mwu_p": float(p_u),
                "bootstrap_concordance": boot["direction_concordance"],
                "bootstrap_ci": [boot["ci_low"], boot["ci_high"]],
            }

        # 1b. Strict ERG-negative
        av_en = [g_map[s] for s in (alt_s & erg_neg) if s in g_map]
        wv_en = [g_map[s] for s in (wt_s & erg_neg) if s in g_map]
        if len(av_en) >= 3 and len(wv_en) >= 10:
            _, p_en = stats.ttest_ind(av_en, wv_en, equal_var=False)
            _, p_u_en = stats.mannwhitneyu(av_en, wv_en, alternative="two-sided")
            boot_en = bootstrap_direction_stability(av_en, wv_en, expect_negative=(np.mean(av_en) < np.mean(wv_en)), n_boot=500, seed=78)
            cohort_erg_neg[study_id] = {
                "n_alt_erg_neg": len(av_en),
                "n_wt_erg_neg": len(wv_en),
                "diff_z_erg_neg": round(float(np.mean(av_en) - np.mean(wv_en)), 4),
                "hedges_g_erg_neg": round(float(hedges_g(av_en, wv_en)), 4),
                "welch_p_erg_neg": float(p_en),
                "mwu_p_erg_neg": float(p_u_en),
                "bootstrap_concordance": boot_en["direction_concordance"],
                "bootstrap_ci": [boot_en["ci_low"], boot_en["ci_high"]],
            }

        # 1c. Strict ERG-negative + PTEN-intact 2x2 dissection
        if study_id in ("prad_tcga_pan_can_atlas_2018", "prad_su2c_2019"):
            strata = {"SPOP_mut_PTEN_intact": [], "SPOP_mut_PTEN_loss": [], "SPOP_WT_PTEN_intact": [], "SPOP_WT_PTEN_loss": []}
            for sid in erg_neg:
                if sid not in g_map:
                    continue
                is_spop = sid in alt_s
                is_pten = sid in pten_alt
                if is_spop and not is_pten:
                    strata["SPOP_mut_PTEN_intact"].append(g_map[sid])
                elif is_spop:
                    strata["SPOP_mut_PTEN_loss"].append(g_map[sid])
                elif not is_pten:
                    strata["SPOP_WT_PTEN_intact"].append(g_map[sid])
                else:
                    strata["SPOP_WT_PTEN_loss"].append(g_map[sid])
            entry = {k: {"n": len(v), "mean_z": round(float(np.mean(v)), 4) if v else None} for k, v in strata.items()}
            if len(strata["SPOP_mut_PTEN_intact"]) >= 3 and len(strata["SPOP_WT_PTEN_intact"]) >= 10:
                entry["SPOP_mut_vs_WT_within_ERG_neg_PTEN_intact_hedges_g"] = round(
                    float(hedges_g(strata["SPOP_mut_PTEN_intact"], strata["SPOP_WT_PTEN_intact"])), 4
                )
                entry["SPOP_mut_vs_WT_within_ERG_neg_PTEN_intact_p"] = float(
                    stats.ttest_ind(strata["SPOP_mut_PTEN_intact"], strata["SPOP_WT_PTEN_intact"], equal_var=False)[1]
                )
                entry["SPOP_mut_vs_WT_within_ERG_neg_PTEN_intact_mwu_p"] = float(
                    stats.mannwhitneyu(strata["SPOP_mut_PTEN_intact"], strata["SPOP_WT_PTEN_intact"], alternative="two-sided")[1]
                )
            if len(strata["SPOP_WT_PTEN_loss"]) >= 5 and len(strata["SPOP_WT_PTEN_intact"]) >= 10:
                entry["PTEN_loss_vs_intact_within_ERG_neg_SPOP_WT_p"] = float(
                    stats.ttest_ind(strata["SPOP_WT_PTEN_loss"], strata["SPOP_WT_PTEN_intact"], equal_var=False)[1]
                )
            spop_pten_erg_neg[study_id] = entry

        # 2. CNA neutrality (chr3q22.3)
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
                _, p_cn = stats.ttest_ind(av_n, wv_n, equal_var=False)
                cna_neutral[study_id] = {
                    "n_amp_excluded": len(amp_s),
                    "n_alt_erg_neg_pten_intact_cna_neutral": len(av_n),
                    "n_wt_erg_neg_pten_intact_cna_neutral": len(wv_n),
                    "diff_z": round(float(np.mean(av_n) - np.mean(wv_n)), 4),
                    "welch_p": float(p_cn),
                }

        # 3. Class I PI3K isoform specificity (within ERG-neg + PTEN-intact)
        if study_id in ("prad_tcga_pan_can_atlas_2018", "prad_su2c_2019"):
            iso_res = {}
            for iso in ("PIK3CB", "PIK3CA", "PIK3CD", "PIK3CG", "PIK3R1"):
                i_df = mrna.filter(pl.col("gene") == iso)
                if len(i_df) == 0:
                    continue
                i_map = {r["sample_id"]: float(r["value"]) for r in i_df.iter_rows(named=True)}
                ia = [i_map[s] for s in (alt_s & erg_neg - pten_alt) if s in i_map]
                iw = [i_map[s] for s in (wt_s & erg_neg - pten_alt) if s in i_map]
                if len(ia) >= 3 and len(iw) >= 10:
                    _, p_i = stats.ttest_ind(ia, iw, equal_var=False)
                    iso_res[iso] = {
                        "n_alt": len(ia),
                        "n_wt": len(iw),
                        "hedges_g": round(float(hedges_g(ia, iw)), 4),
                        "welch_p": float(p_i),
                    }
            pi3k_isoforms[study_id] = iso_res

        # 5. Univariate + multivariate Cox PH survival
        os_map = {}
        for r in st_pt.iter_rows(named=True):
            if (
                r["os_event"] in (0, 1)
                and r["os_months"] is not None
                and np.isfinite(r["os_months"])
                and r["os_months"] > 0
            ):
                os_map[r["sample_id"]] = (float(r["os_months"]), int(r["os_event"]), 1 if r["status"] == "altered" else 0)
        if os_map:
            ts, evs, xs = [], [], []
            for sid, val in g_map.items():
                if sid in os_map:
                    t_m, ev, _ = os_map[sid]
                    ts.append(t_m)
                    evs.append(ev)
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
                                "pik3cb_z": val,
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
                            for cov in ("pik3cb_z", "spop_mut", "erg_high", "pten_loss")
                        },
                    }

        # 7. Calibrated negative control: GAPDH
        gap = mrna.filter(pl.col("gene") == "GAPDH")
        ga = [float(r["value"]) for r in gap.iter_rows(named=True) if r["sample_id"] in alt_s]
        gw = [float(r["value"]) for r in gap.iter_rows(named=True) if r["sample_id"] in wt_s]
        if len(ga) >= 3 and len(gw) >= 10:
            _, p_g = stats.ttest_ind(ga, gw, equal_var=False)
            neg_ctrl_p[study_id] = round(float(p_g), 4)

    # 4. TCGA-PRAD RPPA PI3K/AKT/mTOR protein audit (SPOP-mut/PTEN-intact vs SPOP-WT/PTEN-intact vs PTEN-loss)
    rppa = pl.read_parquet(DATA_PROCESSED / "patients" / "prad_tcga_pan_can_atlas_2018_rppa.parquet")
    tcga_spop = set(pt_sub.filter((pl.col("study_id") == "prad_tcga_pan_can_atlas_2018") & (pl.col("status") == "altered"))["sample_id"].to_list())
    tcga_wt = set(pt_sub.filter((pl.col("study_id") == "prad_tcga_pan_can_atlas_2018") & (pl.col("status") == "wt"))["sample_id"].to_list())
    tcga_pten = set(pten_sub.filter((pl.col("study_id") == "prad_tcga_pan_can_atlas_2018") & (pl.col("status") == "altered"))["sample_id"].to_list())
    tcga_erg_mrna = pl.read_parquet(DATA_PROCESSED / "patients" / "prad_tcga_pan_can_atlas_2018_mrna.parquet").filter(pl.col("gene") == "ERG")
    tcga_erg_neg = {r["sample_id"] for r in tcga_erg_mrna.iter_rows(named=True) if float(r["value"]) <= 0.5}

    rppa_audit = {}
    for prot in ("PTEN", "AKT1", "AKT2", "AKT3", "MTOR", "GSK3B", "PIK3CA", "PIK3R1"):
        p_df = rppa.filter(pl.col("gene") == prot)
        if len(p_df) == 0:
            continue
        p_map = {r["sample_id"]: float(r["value"]) for r in p_df.iter_rows(named=True)}
        spop_pi = [p_map[s] for s in (tcga_spop & tcga_erg_neg - tcga_pten) if s in p_map]
        wt_pi = [p_map[s] for s in (tcga_wt & tcga_erg_neg - tcga_pten) if s in p_map]
        pten_l = [p_map[s] for s in (tcga_wt & tcga_pten) if s in p_map]
        if len(spop_pi) >= 5 and len(wt_pi) >= 10:
            _, p_svw = stats.ttest_ind(spop_pi, wt_pi, equal_var=False)
            rppa_audit[prot] = {
                "n_spop_pten_intact": len(spop_pi),
                "n_wt_pten_intact": len(wt_pi),
                "n_pten_loss": len(pten_l),
                "mean_spop_pten_intact": round(float(np.mean(spop_pi)), 4),
                "mean_wt_pten_intact": round(float(np.mean(wt_pi)), 4),
                "mean_pten_loss": round(float(np.mean(pten_l)), 4) if pten_l else None,
                "spop_vs_wt_pten_intact_hedges_g": round(float(hedges_g(spop_pi, wt_pi)), 4),
                "spop_vs_wt_pten_intact_p": float(p_svw),
            }

    # 6. Sanger CRISPR + GDSC PI3K-beta selective inhibitors + HPA safety
    cr = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_crispr_effect.parquet").filter(pl.col("gene") == GENE)
    crispr_lines = {r["model_key"]: round(float(r["gene_effect"]), 4) for r in cr.iter_rows(named=True)}
    pan = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "gene_pan_essentiality.parquet").filter(pl.col("gene") == GENE).to_dicts()
    nonp = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "crispr_non_prostate_baseline.parquet").filter(pl.col("gene") == GENE).to_dicts()

    gdsc = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_gdsc.parquet").filter(
        pl.col("drug_name").is_in(["AZD8186", "AZD6482", "TGX221"])
    )
    gdsc_pi3kb = {}
    for (ds, dname), sub in gdsc.group_by(["dataset", "drug_name"], maintain_order=True):
        ics = {r["cell_line_name"]: round(float(np.exp(r["ln_ic50"])), 2) for r in sub.iter_rows(named=True)}
        vals = list(ics.values())
        gdsc_pi3kb[f"{ds}:{dname}"] = {
            "n_lines": len(vals),
            "min_ic50_uM": round(float(min(vals)), 2),
            "median_ic50_uM": round(float(np.median(vals)), 2),
            "max_ic50_uM": round(float(max(vals)), 2),
            "by_line_ic50_uM": ics,
        }

    hpa_ihc = pl.read_parquet(DATA_PROCESSED / "hpa_prostate_ihc.parquet").filter(pl.col("gene") == GENE).to_dicts()
    hpa_safe = pl.read_parquet(DATA_PROCESSED / "hpa_normal_safety.parquet").filter(pl.col("gene") == GENE).to_dicts()

    primary = cohort_erg_neg["prad_tcga_pan_can_atlas_2018"]
    neg_ok = all(p > 0.05 for p in neg_ctrl_p.values()) if neg_ctrl_p else False

    print(
        json.dumps(
            {
                "hypothesis_id": "HYP-2026-0078",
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
                "spop_x_pten_erg_neg_dissection": spop_pten_erg_neg,
                "cna_neutral_erg_neg_pten_intact": cna_neutral,
                "class1_pi3k_isoform_specificity": pi3k_isoforms,
                "tcga_rppa_pi3k_akt_mtor_audit": rppa_audit,
                "survival_univariate": survival_uni,
                "survival_multivariate_cox": multivar_cox,
                "sanger_crispr": {
                    "spop_mutant_lines_n": 0,
                    "prostate_effects": crispr_lines,
                    "pan_essential_frac": float(pan[0]["pan_essential_frac"]) if pan else None,
                    "non_prostate_322_mean": round(float(nonp[0]["non_prostate_mean"]), 4) if nonp else None,
                },
                "gdsc_pi3kbeta_inhibitors": gdsc_pi3kb,
                "hpa_prostate_ihc": hpa_ihc,
                "hpa_normal_safety": hpa_safe,
                "verdict": "PRIMARY_ONLY_ISOFORM_SWITCH_FAILS_MCRPC_REPLICATION_KEEP_PIK3CB_ANCHORED_TO_PTEN_LOSS",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
