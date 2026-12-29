"""Strict automated scientific QC gates that must pass before publishing a release."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import polars as pl

from pipeline.utils.paths import DATA_PROCESSED, SCORES_DIR, configure_local_env, load_yaml
from pipeline.utils.provenance import utc_now_iso

COHORTS_DIR = DATA_PROCESSED / "cohorts"
QC_REPORT_PATH = DATA_PROCESSED / "qc_report.json"


def evaluate_qc_gates() -> dict[str, Any]:
    """Run all 6 scientific QC gates (5 subtype positive controls + pan-essentiality zero-tolerance)."""
    configure_local_env()
    scoring_cfg = load_yaml("scoring.yaml")
    qcfg = scoring_cfg["qc_gates"]
    top_n = int(scoring_cfg["dossiers"]["top_novel_targets_per_subtype"])
    subtypes_cfg = load_yaml("subtypes.yaml")["subtypes"]
    cohort_summary = json.loads((COHORTS_DIR / "cohort_summary.json").read_text(encoding="utf-8"))

    gates: list[dict[str, Any]] = []

    # Gate 1: AR / FOXA1 prostate-lineage CRISPR recovery
    ar_df = pl.read_parquet(SCORES_DIR / "targets_ar-lineage.parquet").filter(
        ~pl.col("pan_essential_artifact") & pl.col("lineage_z").is_not_null() & pl.col("lineage_z").is_finite()
    ).sort("lineage_z")
    n_ar_genes = len(ar_df)
    best_pct = 1.0
    found_details: list[str] = []
    if n_ar_genes > 0:
        genes_ordered = ar_df["gene"].to_list()
        for ctrl in ("AR", "FOXA1", "HOXB13"):
            if ctrl in genes_ordered:
                rank = genes_ordered.index(ctrl) + 1
                pct = rank / n_ar_genes
                best_pct = min(best_pct, pct)
                found_details.append(f"{ctrl}: rank {rank}/{n_ar_genes} ({pct*100:.2f}%)")
    g1_pass = bool(n_ar_genes > 100 and best_pct <= float(qcfg["ar_lineage_max_percentile"]))
    gates.append(
        {
            "id": "ar_lineage_recovery",
            "subtype": "ar-lineage",
            "label": f"AR / FOXA1 / HOXB13 prostate-lineage CRISPR recovery (top {int(qcfg['ar_lineage_max_percentile']*100)}%)",
            "status": "PASS" if g1_pass else "FAIL",
            "detail": "; ".join(found_details) if found_details else "AR/FOXA1/HOXB13 not found in lineage CRISPR matrix.",
        }
    )

    # Gate 2: PTEN-deficient PI3K/AKT pathway concordance (targets OR AKT/PI3K drugs in GDSC)
    pten_t = pl.read_parquet(SCORES_DIR / "targets_pten-deficient.parquet").filter(~pl.col("pan_essential_artifact"))
    pten_d = pl.read_parquet(SCORES_DIR / "drugs_pten-deficient.parquet")
    pten_ctrl_targets = {"PIK3CB", "AKT1", "AKT2", "MTOR"}
    pten_ctrl_drugs = {d.upper() for d in subtypes_cfg["pten-deficient"]["positive_control_drugs"]}

    akt_target_hits = pten_t.filter(pl.col("gene").is_in(list(pten_ctrl_targets))).select(
        ["gene", "composite_score", "crispr_hedges_g", "patient_expr_diff"]
    ).to_dicts()
    akt_drug_hits = pten_d.filter(pl.col("drug_name").is_in(list(pten_ctrl_drugs))).select(
        ["drug_name", "composite_score", "gdsc_delta_ln_ic50", "gdsc_mean_z_score"]
    ).to_dicts()
    has_sens_drug = any(
        (np.isfinite(d["gdsc_delta_ln_ic50"]) and d["gdsc_delta_ln_ic50"] < 0)
        or (np.isfinite(d["gdsc_mean_z_score"]) and d["gdsc_mean_z_score"] < 0)
        or d["composite_score"] >= 35.0
        for d in akt_drug_hits
    )
    has_dep_target = any(
        (np.isfinite(t["crispr_hedges_g"]) and t["crispr_hedges_g"] < -0.2) or t["composite_score"] >= 35.0
        for t in akt_target_hits
    )
    g2_pass = bool(has_sens_drug or has_dep_target)
    best_d_str = ", ".join(f"{d['drug_name']} (score={d['composite_score']}, dIC50={d['gdsc_delta_ln_ic50']:.2f})" for d in akt_drug_hits[:3])
    best_t_str = ", ".join(f"{t['gene']} (score={t['composite_score']})" for t in akt_target_hits[:3])
    gates.append(
        {
            "id": "pten_akt_concordance",
            "subtype": "pten-deficient",
            "label": "PI3K/AKT target or AKT inhibitor concordance in PTEN-deficient prostate models",
            "status": "PASS" if g2_pass else "FAIL",
            "detail": f"Targets: [{best_t_str}] | Drugs: [{best_d_str}]",
        }
    )

    # Gate 3: NEPC marker upregulation in nepc_wcm_2016 (EZH2, SYP, CHGA, AURKA, ASCL1, BCL2)
    nepc_t = pl.read_parquet(SCORES_DIR / "targets_rb1-tp53-nepc.parquet")
    nepc_markers = ["EZH2", "SYP", "CHGA", "AURKA", "ASCL1", "BCL2", "DLL3", "SOX2"]
    m_rows = nepc_t.filter(pl.col("gene").is_in(nepc_markers)).select(
        ["gene", "patient_expr_diff", "patient_expr_welch_p", "patient_expr_study"]
    ).to_dicts()
    sig_up = [
        r for r in m_rows
        if np.isfinite(r["patient_expr_diff"])
        and r["patient_expr_diff"] > 0
        and np.isfinite(r["patient_expr_welch_p"])
        and r["patient_expr_welch_p"] < float(qcfg["nepc_marker_max_pvalue"])
    ]
    g3_pass = len(sig_up) >= 2
    gates.append(
        {
            "id": "nepc_marker_upregulation",
            "subtype": "rb1-tp53-nepc",
            "label": f"Canonical NEPC marker upregulation in patient tumors (p < {qcfg['nepc_marker_max_pvalue']})",
            "status": "PASS" if g3_pass else "FAIL",
            "detail": (
                f"{len(sig_up)}/{len(m_rows)} significant: "
                + ", ".join(f"{r['gene']} (diff=+{r['patient_expr_diff']:.2f}, p={r['patient_expr_welch_p']:.2e})" for r in sig_up[:5])
            ),
        }
    )

    # Gate 4: HRD PARP inhibitor recovery
    hrd_d = pl.read_parquet(SCORES_DIR / "drugs_hrd-dna-repair.parquet")
    parp_names = ["OLAPARIB", "RUCAPARIB", "TALAZOPARIB", "NIRAPARIB", "VELIPARIB"]
    parp_hits = hrd_d.filter(pl.col("drug_name").is_in(parp_names)).select(["drug_name", "composite_score", "max_phase"]).to_dicts()
    g4_pass = len(parp_hits) >= 1
    gates.append(
        {
            "id": "hrd_parp_recovery",
            "subtype": "hrd-dna-repair",
            "label": "PARP inhibitor (olaparib/rucaparib/talazoparib/niraparib) recovery in HRD track",
            "status": "PASS" if g4_pass else "FAIL",
            "detail": (
                ", ".join(f"{r['drug_name']} (score={r['composite_score']}, phase={r['max_phase']})" for r in parp_hits)
                if parp_hits
                else "No PARP inhibitors recovered in HRD drug table."
            ),
        }
    )

    # Gate 5: SPOP mutation vs ERG overexpression mutual exclusivity in TCGA-PRAD
    spop_erg = cohort_summary.get("spop_erg_qc") or {}
    p_excl = float(spop_erg.get("p_mutual_exclusivity", 1.0))
    or_val = float(spop_erg.get("odds_ratio", 99.0))
    g5_pass = bool(spop_erg and p_excl < float(qcfg["spop_erg_mutual_exclusivity_max_p"]) and or_val < 0.5)
    gates.append(
        {
            "id": "spop_erg_mutual_exclusivity",
            "subtype": "spop-mutant",
            "label": f"SPOP mutation vs TMPRSS2-ERG mutual exclusivity in TCGA-PRAD (Fisher p < {qcfg['spop_erg_mutual_exclusivity_max_p']})",
            "status": "PASS" if g5_pass else "FAIL",
            "detail": (
                f"N={spop_erg.get('n_samples')}, SPOP={spop_erg.get('n_spop')}, ERG-high={spop_erg.get('n_erg_high')}, "
                f"both={spop_erg.get('both')}, OR={or_val:.3f}, Fisher p={p_excl:.3e}"
                if spop_erg
                else "TCGA-PRAD SPOP/ERG stats missing."
            ),
        }
    )

    # Gate 6: Hard zero-tolerance pan-essential artifact guard in Top 15 Novel Targets
    pan_leaks = 0
    for sub_slug in subtypes_cfg:
        tdf = pl.read_parquet(SCORES_DIR / f"targets_{sub_slug}.parquet")
        top_novel = tdf.filter(~pl.col("pan_essential_artifact") & ~pl.col("is_positive_control")).head(top_n)
        leaks = int(top_novel.filter(pl.col("pan_essential_frac") > 0.80).height)
        pan_leaks += leaks
    g6_pass = pan_leaks <= int(qcfg["max_pan_essential_in_top15"])
    gates.append(
        {
            "id": "pan_essential_zero_tolerance",
            "subtype": "ar-lineage",
            "label": "Zero pan-essential artifacts (>80% non-prostate essential) in Top 15 Novel Targets across all 5 subtypes",
            "status": "PASS" if g6_pass else "FAIL",
            "detail": f"Detected {pan_leaks} pan-essential leaks across all 5 subtypes (max allowed: 0).",
        }
    )

    all_pass = all(g["status"] == "PASS" for g in gates)
    report = {
        "status": "PASS" if all_pass else "FAIL",
        "evaluated_at_utc": utc_now_iso(),
        "passed": sum(1 for g in gates if g["status"] == "PASS"),
        "total": len(gates),
        "gates": gates,
    }
    QC_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
