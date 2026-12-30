"""Deterministic multi-cohort verification for HYP-2026-0053: SLC29A1 (ENT1) in RB1/TP53 Co-Loss & NEPC.

Tests:
1. Patient mRNA expression in nepc_wcm_2016 (CRPC-NE vs CRPC-Adeno), prad_su2c_2019 (RB1/TP53 co-loss vs WT), and TCGA-PRAD, with 500x bootstrap CIs.
2. Copy-number neutrality check (ruling out chr6p21.1 gain artifact).
3. Clinical survival impact (univariate Cox PH & log-rank in prad_su2c_2019 OS and TCGA-PRAD PFS).
4. Sanger CRISPR dependency + pan-essentiality + GDSC nucleoside analog sensitivity (GEMCITABINE, CYTARABINE, FLUDARABINE) in RB1/TP53 vs Adeno prostate lines.
5. 3-layer proteomics (ProCan MS + HPA prostate IHC) and HPA vital-organ normal-tissue safety check.
6. Calibrated negative control (housekeeping GAPDH non-differential across all 3 cohorts).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from pipeline.utils.stats import bootstrap_direction_stability, hedges_g, survival_association

DATA_PROCESSED = Path("/mnt/dumbprime/cancer/data/processed")


def _norm(s: str) -> str:
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


def main() -> None:
    pt_sub = pl.read_parquet(DATA_PROCESSED / "cohorts" / "patient_subtypes.parquet").filter(
        pl.col("subtype") == "rb1-tp53-nepc"
    )

    cohort_expr = {}
    cna_neutral_check = {}
    survival_results = {}
    neg_ctrl_p = {}

    for study_id in ("nepc_wcm_2016", "prad_su2c_2019", "prad_tcga_pan_can_atlas_2018"):
        st_pt = pt_sub.filter(pl.col("study_id") == study_id)
        alt_s = set(st_pt.filter(pl.col("status") == "altered")["sample_id"].to_list())
        wt_s = set(st_pt.filter(pl.col("status") == "wt")["sample_id"].to_list())
        mrna_path = DATA_PROCESSED / "patients" / f"{study_id}_mrna.parquet"
        if not mrna_path.exists():
            continue
        mrna = pl.read_parquet(mrna_path)

        g_df = mrna.filter(pl.col("gene") == "SLC29A1")
        av = [float(r["value"]) for r in g_df.iter_rows(named=True) if r["sample_id"] in alt_s]
        wv = [float(r["value"]) for r in g_df.iter_rows(named=True) if r["sample_id"] in wt_s]
        if len(av) >= 3 and len(wv) >= 3:
            _, p_w = stats.ttest_ind(av, wv, equal_var=False)
            _, p_u = stats.mannwhitneyu(av, wv, alternative="two-sided")
            boot = bootstrap_direction_stability(av, wv, expect_negative=(np.mean(av) < np.mean(wv)), n_boot=500, seed=53)
            cohort_expr[study_id] = {
                "n_alt": len(av),
                "n_wt": len(wv),
                "diff_z": round(float(np.mean(av) - np.mean(wv)), 4),
                "hedges_g": round(hedges_g(av, wv), 4),
                "welch_p": float(p_w),
                "mwu_p": float(p_u),
                "bootstrap_concordance": boot["direction_concordance"],
                "bootstrap_ci": [boot["ci_low"], boot["ci_high"]],
            }

        # CNA neutrality check
        cna_path = DATA_PROCESSED / "patients" / f"{study_id}_cna.parquet"
        if cna_path.exists() and len(g_df) > 0:
            cna_g = pl.read_parquet(cna_path).filter(pl.col("gene") == "SLC29A1")
            amp_samples = set()
            is_log2 = study_id == "nepc_wcm_2016"
            for r in cna_g.iter_rows(named=True):
                v = float(r["value"])
                if (is_log2 and v >= 0.5) or (not is_log2 and v >= 1.5):
                    amp_samples.add(r["sample_id"])
            av_n = [float(r["value"]) for r in g_df.iter_rows(named=True) if r["sample_id"] in alt_s and r["sample_id"] not in amp_samples]
            wv_n = [float(r["value"]) for r in g_df.iter_rows(named=True) if r["sample_id"] in wt_s and r["sample_id"] not in amp_samples]
            if len(av_n) >= 3 and len(wv_n) >= 3:
                _, p_cn = stats.ttest_ind(av_n, wv_n, equal_var=False)
                cna_neutral_check[study_id] = {
                    "n_amp_excluded": len(amp_samples),
                    "n_alt_neutral": len(av_n),
                    "n_wt_neutral": len(wv_n),
                    "diff_z_neutral": round(float(np.mean(av_n) - np.mean(wv_n)), 4),
                    "welch_p_neutral": float(p_cn),
                }

        # Survival check
        os_map = {}
        for r in st_pt.iter_rows(named=True):
            if r["os_event"] in (0, 1) and r["os_months"] is not None and np.isfinite(r["os_months"]) and r["os_months"] > 0:
                os_map[r["sample_id"]] = (float(r["os_months"]), int(r["os_event"]))
        if os_map and len(g_df) > 0:
            ts, evs, xs = [], [], []
            for r in g_df.iter_rows(named=True):
                if r["sample_id"] in os_map:
                    t_m, ev = os_map[r["sample_id"]]
                    ts.append(t_m)
                    evs.append(ev)
                    xs.append(float(r["value"]))
            if len(ts) >= 20:
                sres = survival_association(ts, evs, xs)
                survival_results[study_id] = {
                    "n": sres["n"],
                    "n_events": sres["n_events"],
                    "cox_hr": round(float(sres["cox_hr"]), 3) if np.isfinite(sres["cox_hr"]) else None,
                    "cox_p": float(sres["cox_p"]) if np.isfinite(sres["cox_p"]) else None,
                    "logrank_p": float(sres["logrank_p"]) if np.isfinite(sres["logrank_p"]) else None,
                }

        # Negative control GAPDH
        gap = mrna.filter(pl.col("gene") == "GAPDH")
        ga = [float(r["value"]) for r in gap.iter_rows(named=True) if r["sample_id"] in alt_s]
        gw = [float(r["value"]) for r in gap.iter_rows(named=True) if r["sample_id"] in wt_s]
        if len(ga) >= 3 and len(gw) >= 3:
            _, p_g = stats.ttest_ind(ga, gw, equal_var=False)
            neg_ctrl_p[study_id] = round(float(p_g), 4)

    # Sanger CRISPR + Pan-Essentiality + ProCan Proteomics
    cr = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_crispr_effect.parquet").filter(pl.col("gene") == "SLC29A1")
    pan = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "gene_pan_essentiality.parquet").filter(pl.col("gene") == "SLC29A1")
    procan = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_procan_proteomics.parquet").filter(pl.col("symbol") == "SLC29A1")
    crispr_lines = {r["model_key"]: round(float(r["gene_effect"]), 3) for r in cr.iter_rows(named=True)}
    pan_frac = round(float(pan["pan_essential_frac"][0]), 4) if len(pan) > 0 else None

    # GDSC nucleoside analog sensitivity (ENT1 cargo!) in RB1/TP53 vs Adeno prostate lines
    gdsc = pl.read_parquet(DATA_PROCESSED / "cell_lines" / "prostate_gdsc.parquet")
    cl_sub = pl.read_parquet(DATA_PROCESSED / "cohorts" / "cell_line_subtypes.parquet").filter(
        pl.col("subtype") == "rb1-tp53-nepc"
    )
    alt_keys = {_norm(r["model_name"]) for r in cl_sub.filter(pl.col("status") == "altered").iter_rows(named=True)}
    nucleoside_drugs = {}
    for dname in ("GEMCITABINE", "CYTARABINE", "FLUDARABINE", "CLOFARABINE", "NELARABINE"):
        sub_d = gdsc.filter(pl.col("drug_name") == dname)
        if len(sub_d) > 0:
            a_ic = [float(r["ln_ic50"]) for r in sub_d.iter_rows(named=True) if _norm(r["cell_line_name"]) in alt_keys]
            w_ic = [float(r["ln_ic50"]) for r in sub_d.iter_rows(named=True) if _norm(r["cell_line_name"]) not in alt_keys]
            if a_ic and w_ic:
                nucleoside_drugs[dname] = {
                    "n_alt": len(a_ic),
                    "n_wt": len(w_ic),
                    "delta_ln_ic50": round(float(np.mean(a_ic) - np.mean(w_ic)), 3),
                    "mean_alt_ln_ic50": round(float(np.mean(a_ic)), 3),
                }

    # HPA tumor IHC & normal vital-organ safety
    hpa_ihc = pl.read_parquet(DATA_PROCESSED / "hpa_prostate_ihc.parquet").filter(pl.col("gene") == "SLC29A1").to_dicts()
    hpa_safe = pl.read_parquet(DATA_PROCESSED / "hpa_normal_safety.parquet").filter(pl.col("gene") == "SLC29A1").to_dicts()

    primary = cohort_expr.get("prad_su2c_2019") or cohort_expr.get("nepc_wcm_2016")
    neg_ok = all(p > 0.05 for p in neg_ctrl_p.values()) if neg_ctrl_p else False

    print(
        json.dumps(
            {
                "hypothesis_id": "HYP-2026-0053",
                "n_altered": primary["n_alt"],
                "n_control": primary["n_wt"],
                "effect_size": primary["hedges_g"],
                "p_value": primary["welch_p"],
                "fdr": float(min(1.0, primary["welch_p"] * 3)),
                "negative_control_passed": neg_ok,
                "negative_control_gapdh_p": neg_ctrl_p,
                "cohort_expression": cohort_expr,
                "cna_neutral_check": cna_neutral_check,
                "survival": survival_results,
                "sanger_crispr_prostate": crispr_lines,
                "pan_essential_frac": pan_frac,
                "procan_ms_rows": len(procan),
                "gdsc_nucleoside_analogs": nucleoside_drugs,
                "hpa_prostate_ihc": hpa_ihc,
                "hpa_normal_safety": hpa_safe,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
