"""Track A: Deterministic novel genetic target discovery with pan-essentiality & safety guards."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import polars as pl

from pipeline.utils.paths import (
    CELL_LINES_DIR,
    DATA_PROCESSED,
    PATIENTS_DIR,
    SCORES_DIR,
    configure_local_env,
    load_yaml,
)
from pipeline.utils.stats import bh_fdr, compare_two_groups, survival_association

COHORTS_DIR = DATA_PROCESSED / "cohorts"


def _norm_name(s: str) -> str:
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


def _clip01(x: float) -> float:
    if not np.isfinite(x):
        return 0.0
    return float(max(0.0, min(1.0, x)))


def _build_gene_annotations() -> dict[str, dict[str, Any]]:
    """Aggregate pan-essentiality, 3-layer proteomics, druggability, safety, and ClinVar per gene."""
    ann: dict[str, dict[str, Any]] = {}

    def _entry(g: str) -> dict[str, Any]:
        e = ann.get(g)
        if e is None:
            e = {
                "gene": g,
                "pan_essential_frac": 0.0,
                "non_prostate_crispr_mean": float("nan"),
                "non_prostate_crispr_sd": float("nan"),
                "prostate_crispr_mean": float("nan"),
                "hpa_prostate_ihc_frac": float("nan"),
                "procan_prostate_detected": False,
                "procan_prostate_mean": float("nan"),
                "vital_ihc_max": float("nan"),
                "vital_rna_max_ntpm": float("nan"),
                "prostate_normal_ntpm": float("nan"),
                "ot_association_score": 0.0,
                "tractable_sm": False,
                "tractable_ab": False,
                "tractable_protac": False,
                "tractable_clinical_precedence": False,
                "ot_safety_liabilities": 0,
                "chembl_max_phase": 0,
                "chembl_drug_count": 0,
                "clinvar_pathogenic_alleles": 0,
            }
            ann[g] = e
        return e

    # 1. Pan-essentiality
    pan_p = CELL_LINES_DIR / "gene_pan_essentiality.parquet"
    if pan_p.exists():
        for r in pl.read_parquet(pan_p).iter_rows(named=True):
            e = _entry(str(r["gene"]).upper())
            if r["pan_essential_frac"] is not None and np.isfinite(r["pan_essential_frac"]):
                e["pan_essential_frac"] = float(r["pan_essential_frac"])

    # 2. Non-prostate CRISPR baseline
    base_p = CELL_LINES_DIR / "crispr_non_prostate_baseline.parquet"
    if base_p.exists():
        for r in pl.read_parquet(base_p).iter_rows(named=True):
            e = _entry(str(r["gene"]).upper())
            e["non_prostate_crispr_mean"] = float(r["non_prostate_mean"])
            e["non_prostate_crispr_sd"] = float(r["non_prostate_sd"])

    # 3. HPA prostate IHC
    ihc_p = DATA_PROCESSED / "hpa_prostate_ihc.parquet"
    if ihc_p.exists():
        for r in pl.read_parquet(ihc_p).iter_rows(named=True):
            e = _entry(str(r["gene"]).upper())
            if r.get("prostate_ihc_high_med_frac") is not None:
                e["hpa_prostate_ihc_frac"] = float(r["prostate_ihc_high_med_frac"])

    # 4. ProCan-DepMapSanger cell-line mass-spec proteomics
    procan_p = CELL_LINES_DIR / "prostate_procan_proteomics.parquet"
    if procan_p.exists():
        pdf = pl.read_parquet(procan_p)
        if len(pdf) > 0:
            cols_l = {c.lower(): c for c in pdf.columns}
            g_c = cols_l.get("symbol", cols_l.get("gene_symbol"))
            v_c = cols_l.get("protein_intensity", cols_l.get("zscore"))
            if g_c:
                agg_df = pdf.with_columns(
                    [
                        pl.col(g_c).cast(pl.Utf8).str.to_uppercase().alias("gene"),
                        (pl.col(v_c).cast(pl.Float64, strict=False) if v_c else pl.lit(1.0)).alias("val"),
                    ]
                ).filter(pl.col("gene").is_not_null() & (pl.col("gene") != "")).group_by("gene").agg(
                    pl.col("val").mean().alias("p_mean")
                )
                for r in agg_df.iter_rows(named=True):
                    e = _entry(str(r["gene"]))
                    e["procan_prostate_detected"] = True
                    if r["p_mean"] is not None and np.isfinite(r["p_mean"]):
                        e["procan_prostate_mean"] = float(r["p_mean"])

    # 5. HPA Normal Safety
    ns_p = DATA_PROCESSED / "hpa_normal_safety.parquet"
    if ns_p.exists():
        for r in pl.read_parquet(ns_p).iter_rows(named=True):
            e = _entry(str(r["gene"]).upper())
            for k_src, k_dst in [
                ("vital_ihc_max", "vital_ihc_max"),
                ("vital_rna_max_ntpm", "vital_rna_max_ntpm"),
                ("prostate_normal_ntpm", "prostate_normal_ntpm"),
            ]:
                v = r.get(k_src)
                if v is not None and np.isfinite(v):
                    e[k_dst] = float(v)

    # 6. Open Targets
    ot_p = DATA_PROCESSED / "opentargets_targets.parquet"
    if ot_p.exists():
        for r in pl.read_parquet(ot_p).iter_rows(named=True):
            e = _entry(str(r["gene"]).upper())
            e["ot_association_score"] = float(r.get("ot_association_score") or 0.0)
            e["tractable_sm"] = bool(r.get("tractable_sm"))
            e["tractable_ab"] = bool(r.get("tractable_ab"))
            e["tractable_protac"] = bool(r.get("tractable_protac"))
            e["tractable_clinical_precedence"] = bool(r.get("tractable_clinical_precedence"))
            e["ot_safety_liabilities"] = int(r.get("ot_safety_liabilities") or 0)

    # 7. ChEMBL clinical drug targets
    ch_p = DATA_PROCESSED / "chembl_drug_targets.parquet"
    if ch_p.exists():
        ch = pl.read_parquet(ch_p)
        if len(ch) > 0:
            agg = ch.group_by("target_gene").agg(
                [pl.col("max_phase").max().alias("mp"), pl.col("drug_name").n_unique().alias("dc")]
            )
            for r in agg.iter_rows(named=True):
                e = _entry(str(r["target_gene"]).upper())
                e["chembl_max_phase"] = int(r["mp"] or 0)
                e["chembl_drug_count"] = int(r["dc"] or 0)

    # 8. ClinVar (annotate existing genes only — avoid adding 70k+ non-coding ClinVar loci)
    cv_p = DATA_PROCESSED / "clinvar_genes.parquet"
    if cv_p.exists():
        for r in pl.read_parquet(cv_p).iter_rows(named=True):
            g = str(r["gene"]).upper()
            if g in ann:
                ann[g]["clinvar_pathogenic_alleles"] = int(r.get("clinvar_pathogenic_alleles") or 0)

    return ann


def _compute_patient_gene_stats(
    subtype_slug: str,
    primary_cohorts: list[str],
    patient_subtypes: pl.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Compute patient differential mRNA expression, TCGA RPPA protein diff, and survival per gene."""
    sub_pt = patient_subtypes.filter(pl.col("subtype") == subtype_slug)
    gene_stats: dict[str, dict[str, Any]] = {}

    for study_id in primary_cohorts:
        st_pt = sub_pt.filter(pl.col("study_id") == study_id)
        if len(st_pt) == 0:
            continue
        alt_samples = set(st_pt.filter(pl.col("status") == "altered")["sample_id"].to_list())
        wt_samples = set(st_pt.filter(pl.col("status") == "wt")["sample_id"].to_list())
        if len(alt_samples) < 3 or len(wt_samples) < 3:
            continue

        # Survival lookup per sample
        os_map: dict[str, tuple[float, int]] = {}
        for r in st_pt.iter_rows(named=True):
            if r["os_event"] in (0, 1) and r["os_months"] is not None and np.isfinite(r["os_months"]) and r["os_months"] > 0:
                os_map[str(r["sample_id"])] = (float(r["os_months"]), int(r["os_event"]))

        mrna_path = PATIENTS_DIR / f"{study_id}_mrna.parquet"
        if mrna_path.exists():
            mrna = pl.read_parquet(mrna_path)
            if len(mrna) > 0:
                # Partition by gene in pure Python/NumPy for exact stats
                by_gene: dict[str, tuple[list[float], list[float], list[float], list[int], list[float]]] = {}
                for r in mrna.iter_rows(named=True):
                    g = str(r["gene"]).upper()
                    sid = str(r["sample_id"])
                    v = float(r["value"])
                    if not np.isfinite(v):
                        continue
                    slot = by_gene.get(g)
                    if slot is None:
                        slot = ([], [], [], [], [])
                        by_gene[g] = slot
                    if sid in alt_samples:
                        slot[0].append(v)
                    elif sid in wt_samples:
                        slot[1].append(v)
                    if sid in os_map:
                        t_m, ev = os_map[sid]
                        slot[2].append(t_m)
                        slot[3].append(ev)
                        slot[4].append(v)

                for g, (a_vals, w_vals, s_t, s_e, s_x) in by_gene.items():
                    if len(a_vals) < 3 or len(w_vals) < 3:
                        continue
                    cmp = compare_two_groups(a_vals, w_vals)
                    rec = gene_stats.setdefault(
                        g,
                        {
                            "expr_diff": float("nan"),
                            "expr_hedges_g": float("nan"),
                            "expr_welch_p": float("nan"),
                            "expr_study": None,
                            "expr_n_alt": 0,
                            "expr_n_wt": 0,
                            "rppa_diff": float("nan"),
                            "cox_hr": float("nan"),
                            "logrank_p": float("nan"),
                            "survival_study": None,
                        },
                    )
                    # Prefer first primary cohort (e.g., nepc_wcm_2016 for NEPC, prad_su2c_2019 for mCRPC)
                    if rec["expr_study"] is None or (
                        np.isfinite(cmp["hedges_g"])
                        and abs(cmp["hedges_g"]) > abs(rec["expr_hedges_g"] if np.isfinite(rec["expr_hedges_g"]) else 0.0)
                        and study_id == primary_cohorts[0]
                    ):
                        rec["expr_diff"] = cmp["mean_diff"]
                        rec["expr_hedges_g"] = cmp["hedges_g"]
                        rec["expr_welch_p"] = cmp["welch_p"]
                        rec["expr_study"] = study_id
                        rec["expr_n_alt"] = int(cmp["n_a"])
                        rec["expr_n_wt"] = int(cmp["n_b"])

                    if rec["survival_study"] is None and len(s_t) >= 20 and sum(s_e) >= 8:
                        surv = survival_association(s_t, s_e, s_x, include_km_curves=False)
                        if np.isfinite(surv["cox_hr"]):
                            rec["cox_hr"] = surv["cox_hr"]
                            rec["logrank_p"] = surv["logrank_p"]
                            rec["survival_study"] = study_id

        # TCGA RPPA protein abundance contrast
        rppa_path = PATIENTS_DIR / f"{study_id}_rppa.parquet"
        if rppa_path.exists():
            rppa = pl.read_parquet(rppa_path)
            if len(rppa) > 0:
                by_gene_r: dict[str, tuple[list[float], list[float]]] = {}
                for r in rppa.iter_rows(named=True):
                    g = str(r["gene"]).upper()
                    sid = str(r["sample_id"])
                    v = float(r["value"])
                    if not np.isfinite(v):
                        continue
                    slot = by_gene_r.setdefault(g, ([], []))
                    if sid in alt_samples:
                        slot[0].append(v)
                    elif sid in wt_samples:
                        slot[1].append(v)
                for g, (a_v, w_v) in by_gene_r.items():
                    if len(a_v) >= 3 and len(w_v) >= 3:
                        rec = gene_stats.setdefault(
                            g,
                            {
                                "expr_diff": float("nan"), "expr_hedges_g": float("nan"),
                                "expr_welch_p": float("nan"), "expr_study": None,
                                "expr_n_alt": 0, "expr_n_wt": 0,
                                "rppa_diff": float("nan"), "cox_hr": float("nan"),
                                "logrank_p": float("nan"), "survival_study": None,
                            },
                        )
                        rec["rppa_diff"] = float(np.mean(a_v) - np.mean(w_v))

    return gene_stats


def score_targets() -> dict[str, Any]:
    """Run Track A novel genetic target discovery across all 5 lethal prostate subtypes."""
    configure_local_env()
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    subtypes_cfg = load_yaml("subtypes.yaml")["subtypes"]
    scoring_cfg = load_yaml("scoring.yaml")
    max_pan_frac = float(scoring_cfg["pan_essentiality"]["max_non_prostate_essential_frac"])

    cohort_summary = json.loads((COHORTS_DIR / "cohort_summary.json").read_text(encoding="utf-8"))
    cl_subtypes = pl.read_parquet(COHORTS_DIR / "cell_line_subtypes.parquet")
    pt_subtypes = pl.read_parquet(COHORTS_DIR / "patient_subtypes.parquet")

    crispr_df = pl.read_parquet(CELL_LINES_DIR / "prostate_crispr_effect.parquet")
    ann = _build_gene_annotations()

    # Map model_key -> normalized key for matching
    crispr_by_gene: dict[str, list[tuple[str, float]]] = {}
    if len(crispr_df) > 0:
        for r in crispr_df.iter_rows(named=True):
            g = str(r["gene"]).upper()
            mk = str(r["model_key"])
            val = float(r["gene_effect"])
            if np.isfinite(val):
                crispr_by_gene.setdefault(g, []).append((mk, val))

    # Precompute prostate mean CRISPR per gene
    for g, pairs in crispr_by_gene.items():
        if g in ann:
            ann[g]["prostate_crispr_mean"] = float(np.mean([v for _, v in pairs]))

    all_subtype_dfs: list[pl.DataFrame] = []
    summary_out: dict[str, Any] = {}

    for sub_slug, scfg in subtypes_cfg.items():
        ev_mode = cohort_summary["cell_lines"][sub_slug]["evidence_mode"]
        weights = scoring_cfg["target_weights"][ev_mode]
        pos_controls = {g.upper() for g in scfg.get("positive_control_targets", [])}
        drivers = {g.upper() for g in scfg.get("driver_genes", [])}

        # Map subtype cell-line status
        sub_cl = cl_subtypes.filter(pl.col("subtype") == sub_slug)
        alt_keys: set[str] = set()
        wt_keys: set[str] = set()
        for r in sub_cl.iter_rows(named=True):
            ks = {str(r["model_id"]), str(r["broad_id"] or ""), _norm_name(r["model_name"])}
            if r["status"] == "altered":
                alt_keys.update(ks)
            elif r["status"] == "wt":
                wt_keys.update(ks)

        pt_gene_stats = _compute_patient_gene_stats(
            sub_slug, scfg.get("primary_patient_cohorts", []), pt_subtypes
        )

        # Evaluate full gene universe
        gene_universe = sorted(set(ann.keys()) | set(crispr_by_gene.keys()) | set(pt_gene_stats.keys()))
        rows: list[dict[str, Any]] = []

        for g in gene_universe:
            a = ann.get(g, {})
            pan_frac = float(a.get("pan_essential_frac", 0.0))
            pan_artifact = pan_frac > max_pan_frac
            np_mean = float(a.get("non_prostate_crispr_mean", float("nan")))
            np_sd = float(a.get("non_prostate_crispr_sd", float("nan")))

            # 1. Prostate CRISPR dependency stats
            pairs = crispr_by_gene.get(g, [])
            alt_vals: list[float] = []
            wt_vals: list[float] = []
            all_p_vals: list[float] = []
            for mk, val in pairs:
                all_p_vals.append(val)
                mk_head = _norm_name(mk.split("_")[0])
                if mk in alt_keys or mk_head in alt_keys:
                    alt_vals.append(val)
                elif mk in wt_keys or mk_head in wt_keys:
                    wt_vals.append(val)

            cmp_cl = compare_two_groups(alt_vals, wt_vals)
            p_mean = float(np.mean(all_p_vals)) if all_p_vals else float("nan")
            lineage_delta = (p_mean - np_mean) if (np.isfinite(p_mean) and np.isfinite(np_mean)) else float("nan")
            lineage_z = (
                lineage_delta / max(0.10, np_sd)
                if (np.isfinite(lineage_delta) and np.isfinite(np_sd))
                else float("nan")
            )

            # CRISPR sub-score in [0, 1] (more negative gene_effect = stronger kill)
            if sub_slug == "ar-lineage":
                # Combine prostate-vs-non-prostate selectivity + AR+ vs AR- contrast
                lin_s = _clip01((-lineage_z) / 3.5) if np.isfinite(lineage_z) else 0.0
                ar_s = _clip01((-cmp_cl["hedges_g"]) / 2.5) if np.isfinite(cmp_cl["hedges_g"]) else 0.0
                abs_kill = _clip01((-float(np.mean(alt_vals))) / 1.0) if alt_vals else (_clip01((-p_mean) / 1.0) if np.isfinite(p_mean) else 0.0)
                crispr_score = 0.55 * lin_s + 0.25 * ar_s + 0.20 * abs_kill
            else:
                g_eff = cmp_cl["hedges_g"]
                diff_cl = cmp_cl["mean_diff"]
                abs_alt = float(np.mean(alt_vals)) if alt_vals else float("nan")
                s_g = _clip01((-g_eff) / 2.5) if np.isfinite(g_eff) else 0.0
                s_d = _clip01((-diff_cl) / 0.5) if np.isfinite(diff_cl) else 0.0
                s_abs = _clip01((-abs_alt) / 0.8) if np.isfinite(abs_alt) else 0.0
                crispr_score = 0.45 * s_g + 0.30 * s_d + 0.25 * s_abs

            # Baseline non-pan-essential prostate expression/activity (for PT-ONLY mode)
            base_non_ess = (
                _clip01((1.0 - pan_frac) * (0.5 + 0.5 * (_clip01((-p_mean) / 0.8) if np.isfinite(p_mean) else 0.4)))
                if not pan_artifact
                else 0.0
            )

            # 2. Patient grounding sub-score in [0, 1]
            pts = pt_gene_stats.get(g, {})
            e_g = float(pts.get("expr_hedges_g", float("nan")))
            e_p = float(pts.get("expr_welch_p", float("nan")))
            cox_hr = float(pts.get("cox_hr", float("nan")))
            lr_p = float(pts.get("logrank_p", float("nan")))

            s_expr = _clip01(e_g / 1.5) if np.isfinite(e_g) else 0.0
            s_expr_p = _clip01(-math.log10(max(e_p, 1e-12)) / 5.0) if (np.isfinite(e_p) and np.isfinite(e_g) and e_g > 0) else 0.0
            s_surv = _clip01((cox_hr - 1.0) / 1.0) if (np.isfinite(cox_hr) and cox_hr > 1.0) else 0.0
            if np.isfinite(lr_p) and lr_p < 0.05 and s_surv > 0:
                s_surv = _clip01(s_surv + 0.25)
            patient_score = 0.45 * s_expr + 0.30 * s_expr_p + 0.25 * s_surv

            # 3. 3-Layer Proteomics sub-score in [0, 1]
            ihc_frac = float(a.get("hpa_prostate_ihc_frac", float("nan")))
            rppa_d = float(pts.get("rppa_diff", float("nan")))
            procan_det = bool(a.get("procan_prostate_detected", False))
            s_ihc = _clip01(ihc_frac) if np.isfinite(ihc_frac) else 0.0
            s_rppa = _clip01((rppa_d + 0.2) / 1.0) if np.isfinite(rppa_d) else 0.0
            s_procan = 0.85 if procan_det else 0.0
            # Average available proteomics layers (reward multi-layer confirmation)
            prot_parts = []
            if np.isfinite(ihc_frac):
                prot_parts.append(s_ihc)
            if procan_det:
                prot_parts.append(s_procan)
            if np.isfinite(rppa_d):
                prot_parts.append(s_rppa)
            proteomics_score = float(np.mean(prot_parts)) if prot_parts else 0.0

            # 4. Druggability & Tractability sub-score in [0, 1]
            ot_s = float(a.get("ot_association_score", 0.0))
            tract_bonus = (
                (0.45 if a.get("tractable_clinical_precedence") else 0.0)
                + (0.30 if a.get("tractable_sm") else 0.0)
                + (0.15 if a.get("tractable_ab") else 0.0)
                + (0.10 if a.get("tractable_protac") else 0.0)
            )
            ch_phase = int(a.get("chembl_max_phase", 0))
            ch_s = {4: 1.0, 3: 0.8, 2: 0.65, 1: 0.4}.get(ch_phase, 0.0)
            druggability_score = _clip01(max(tract_bonus, ch_s) * 0.75 + ot_s * 0.25)

            # 5. Normal-Tissue Safety & Specificity sub-score in [0, 1]
            v_ihc = float(a.get("vital_ihc_max", float("nan")))
            v_rna = float(a.get("vital_rna_max_ntpm", float("nan")))
            safety_liab = int(a.get("ot_safety_liabilities", 0))
            s_ihc_safe = (1.0 - _clip01(v_ihc)) if np.isfinite(v_ihc) else 0.55
            s_rna_safe = (1.0 - _clip01(math.log10(max(v_rna, 0.1) + 1.0) / 3.0)) if np.isfinite(v_rna) else 0.55
            liab_pen = min(0.35, 0.08 * safety_liab)
            pan_pen = 0.50 if pan_artifact else (0.25 * _clip01((pan_frac - 0.3) / 0.5))
            safety_score = _clip01(0.50 * s_ihc_safe + 0.50 * s_rna_safe - liab_pen - pan_pen)

            if ev_mode == "cell_line_and_patient":
                composite = 100.0 * (
                    weights["crispr_dependency"] * crispr_score
                    + weights["patient_grounding"] * patient_score
                    + weights["proteomics"] * proteomics_score
                    + weights["druggability"] * druggability_score
                    + weights["safety_specificity"] * safety_score
                )
            else:
                composite = 100.0 * (
                    weights["patient_grounding"] * patient_score
                    + weights["proteomics"] * proteomics_score
                    + weights["baseline_prostate_non_essential"] * base_non_ess
                    + weights["druggability"] * druggability_score
                    + weights["safety_specificity"] * safety_score
                )

            rows.append(
                {
                    "subtype": sub_slug,
                    "gene": g,
                    "evidence_mode": ev_mode,
                    "composite_score": round(float(composite), 2),
                    "crispr_dependency_score": round(float(crispr_score), 4),
                    "patient_grounding_score": round(float(patient_score), 4),
                    "proteomics_score": round(float(proteomics_score), 4),
                    "druggability_score": round(float(druggability_score), 4),
                    "safety_specificity_score": round(float(safety_score), 4),
                    "baseline_non_ess_score": round(float(base_non_ess), 4),
                    "pan_essential_frac": round(float(pan_frac), 4),
                    "pan_essential_artifact": bool(pan_artifact),
                    "is_positive_control": g in pos_controls,
                    "is_subtype_driver": g in drivers,
                    "prostate_lines_alt_n": int(cmp_cl["n_a"]),
                    "prostate_lines_wt_n": int(cmp_cl["n_b"]),
                    "crispr_hedges_g": float(cmp_cl["hedges_g"]),
                    "crispr_welch_p": float(cmp_cl["welch_p"]),
                    "prostate_crispr_mean": float(p_mean),
                    "lineage_delta": float(lineage_delta),
                    "lineage_z": float(lineage_z),
                    "patient_expr_study": pts.get("expr_study") or "",
                    "patient_expr_diff": float(pts.get("expr_diff", float("nan"))),
                    "patient_expr_hedges_g": float(e_g),
                    "patient_expr_welch_p": float(e_p),
                    "patient_expr_n_alt": int(pts.get("expr_n_alt", 0)),
                    "patient_expr_n_wt": int(pts.get("expr_n_wt", 0)),
                    "cox_hr": float(cox_hr),
                    "logrank_p": float(lr_p),
                    "survival_study": pts.get("survival_study") or "",
                    "hpa_prostate_ihc_frac": float(ihc_frac),
                    "procan_prostate_detected": bool(procan_det),
                    "rppa_diff": float(rppa_d),
                    "vital_ihc_max": float(v_ihc),
                    "vital_rna_max_ntpm": float(v_rna),
                    "ot_association_score": float(ot_s),
                    "chembl_max_phase": int(ch_phase),
                    "chembl_drug_count": int(a.get("chembl_drug_count", 0)),
                    "clinvar_pathogenic_alleles": int(a.get("clinvar_pathogenic_alleles", 0)),
                }
            )

        df = pl.DataFrame(rows)
        # Compute BH-FDR for patient expression p-values
        q_expr = bh_fdr(df["patient_expr_welch_p"].to_numpy())
        df = df.with_columns(pl.Series("patient_expr_fdr", q_expr)).sort(
            ["pan_essential_artifact", "composite_score"], descending=[False, True]
        )
        df.write_parquet(SCORES_DIR / f"targets_{sub_slug}.parquet")
        all_subtype_dfs.append(df)

        non_pan = df.filter(~pl.col("pan_essential_artifact"))
        summary_out[sub_slug] = {
            "evidence_mode": ev_mode,
            "total_genes_scored": len(df),
            "pan_essential_excluded": int(df.filter(pl.col("pan_essential_artifact")).height),
            "top5_non_pan": non_pan.head(5).select(["gene", "composite_score", "is_positive_control"]).to_dicts(),
        }

    pl.concat(all_subtype_dfs).write_parquet(SCORES_DIR / "all_targets.parquet")
    return summary_out
