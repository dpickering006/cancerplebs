"""Export QC-gated multi-omic scores, ~150+ wet-lab dossiers, and downloadable CSV/Parquet files."""

from __future__ import annotations

import datetime as dt
import gzip
import json
import math
import shutil
from typing import Any

import polars as pl

from pipeline.enrich.wetlab_protocol import generate_drug_checklist, generate_target_checklist
from pipeline.utils.paths import (
    DATA_PROCESSED,
    ENRICH_DIR,
    SCORES_DIR,
    SITE_DATA_DIR,
    SITE_DOWNLOADS_DIR,
    configure_local_env,
    load_yaml,
)
from pipeline.utils.provenance import compute_release_fingerprint, load_manifest, utc_now_iso

COHORTS_DIR = DATA_PROCESSED / "cohorts"
QC_REPORT_PATH = DATA_PROCESSED / "qc_report.json"


def _clean_num(v: Any, digits: int = 3) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        if not math.isfinite(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def collect_top_terms_for_enrichment() -> list[str]:
    """Return unique top target genes & drug names across all 5 subtypes for live API enrichment."""
    subtypes_cfg = load_yaml("subtypes.yaml")["subtypes"]
    scoring_cfg = load_yaml("scoring.yaml")["dossiers"]
    top_t = int(scoring_cfg["top_novel_targets_per_subtype"])
    top_d = int(scoring_cfg["top_repurposing_drugs_per_subtype"])

    terms: set[str] = set()
    for sub_slug in subtypes_cfg:
        tp = SCORES_DIR / f"targets_{sub_slug}.parquet"
        if tp.exists():
            tdf = pl.read_parquet(tp).filter(~pl.col("pan_essential_artifact"))
            terms.update(tdf.filter(~pl.col("is_positive_control")).head(top_t)["gene"].to_list())
            terms.update(tdf.filter(pl.col("is_positive_control")).head(3)["gene"].to_list())
        dp = SCORES_DIR / f"drugs_{sub_slug}.parquet"
        if dp.exists():
            ddf = pl.read_parquet(dp)
            terms.update(ddf.filter(~pl.col("is_positive_control")).head(top_d)["drug_name"].to_list())
            terms.update(ddf.filter(pl.col("is_positive_control")).head(3)["drug_name"].to_list())
    return sorted(terms)


def export_release(*, allow_failed_qc: bool = False) -> dict[str, Any]:
    """Write validated JSON payloads to site/src/data/releases/latest/ and bulk files to site/public/downloads/."""
    configure_local_env()
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SITE_DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

    qc = json.loads(QC_REPORT_PATH.read_text(encoding="utf-8"))
    if qc["status"] != "PASS" and not allow_failed_qc:
        raise RuntimeError(f"Refusing to export release: QC gate status is {qc['status']}. Inspect {QC_REPORT_PATH}.")

    subtypes_cfg = load_yaml("subtypes.yaml")["subtypes"]
    dcfg = load_yaml("scoring.yaml")["dossiers"]
    top_t = int(dcfg["top_novel_targets_per_subtype"])
    top_d = int(dcfg["top_repurposing_drugs_per_subtype"])

    cohort_summary = json.loads((COHORTS_DIR / "cohort_summary.json").read_text(encoding="utf-8"))
    manifest = load_manifest()
    fingerprint = compute_release_fingerprint(manifest)
    today_ver = f"v{dt.datetime.now(dt.UTC).strftime('%Y.%m.%d')}"

    ct_records = (
        json.loads((ENRICH_DIR / "clinical_trials.json").read_text(encoding="utf-8")).get("records", {})
        if (ENRICH_DIR / "clinical_trials.json").exists()
        else {}
    )
    epmc_records = (
        json.loads((ENRICH_DIR / "europe_pmc.json").read_text(encoding="utf-8")).get("records", {})
        if (ENRICH_DIR / "europe_pmc.json").exists()
        else {}
    )

    subtype_summaries: list[dict[str, Any]] = []
    target_dossiers: list[dict[str, Any]] = []
    drug_dossiers: list[dict[str, Any]] = []

    for sub_slug, scfg in subtypes_cfg.items():
        cl_info = cohort_summary["cell_lines"][sub_slug]
        ev_mode = cl_info["evidence_mode"]
        badge = "CL+PT" if ev_mode == "cell_line_and_patient" else "PT-ONLY"
        pt_total = sum(
            cohort_summary["patients"].get(st, {}).get("total_samples", 0)
            for st in scfg.get("primary_patient_cohorts", [])
        )
        pt_altered = sum(
            cohort_summary["patients"].get(st, {}).get(sub_slug, 0)
            for st in scfg.get("primary_patient_cohorts", [])
        )

        tdf = pl.read_parquet(SCORES_DIR / f"targets_{sub_slug}.parquet").filter(~pl.col("pan_essential_artifact"))
        ddf = pl.read_parquet(SCORES_DIR / f"drugs_{sub_slug}.parquet")

        # Select Top 15 novel targets + up to 3 top positive controls
        novel_t = tdf.filter(~pl.col("is_positive_control")).head(top_t)
        ctrl_t = tdf.filter(pl.col("is_positive_control")).head(3)
        selected_t = pl.concat([novel_t, ctrl_t]).unique(subset=["gene"], maintain_order=True).sort(
            "composite_score", descending=True
        )

        # Select Top 15 novel repurposing drugs + up to 3 top positive controls
        novel_d = ddf.filter(~pl.col("is_positive_control") & ~pl.col("is_soc")).head(top_d)
        ctrl_d = ddf.filter(pl.col("is_positive_control") | pl.col("is_soc")).head(3)
        selected_d = (
            pl.concat([novel_d, ctrl_d]).unique(subset=["drug_name"], maintain_order=True).sort(
                "composite_score", descending=True
            )
            if len(ddf) > 0
            else pl.DataFrame()
        )

        sub_top_targets: list[dict[str, Any]] = []
        for r in selected_t.iter_rows(named=True):
            gene = str(r["gene"])
            ct_info = ct_records.get(gene, {})
            ep_info = epmc_records.get(gene, {})
            tags = [badge]
            if r["is_positive_control"]:
                tags.append("CTRL")
            if r["chembl_max_phase"] >= 4:
                tags.append("DRUGGABLE-P4")
            elif r["chembl_max_phase"] >= 2:
                tags.append(f"DRUGGABLE-P{r['chembl_max_phase']}")
            if ct_info.get("active_count", 0) == 0:
                tags.append("UNTESTED")

            note_parts = []
            if ev_mode == "cell_line_and_patient" and _clean_num(r["crispr_hedges_g"], 2) is not None:
                note_parts.append(f"CRISPR g={r['crispr_hedges_g']:.2f}")
            if _clean_num(r["patient_expr_diff"], 2) is not None:
                note_parts.append(f"{r['patient_expr_study']} dZ={r['patient_expr_diff']:+.2f}")
            if _clean_num(r["hpa_prostate_ihc_frac"], 2) is not None:
                note_parts.append(f"HPA IHC {int(r['hpa_prostate_ihc_frac']*100)}%")
            if r["procan_prostate_detected"]:
                note_parts.append("ProCan MS+")

            sub_top_targets.append(
                {
                    "gene": gene,
                    "score": float(r["composite_score"]),
                    "is_positive_control": bool(r["is_positive_control"]),
                    "tags": tags,
                    "note": " · ".join(note_parts) if note_parts else "Multi-omic prioritized candidate",
                }
            )

            components = (
                {
                    "crispr_dependency": _clean_num(r["crispr_dependency_score"], 3),
                    "patient_grounding": _clean_num(r["patient_grounding_score"], 3),
                    "proteomics": _clean_num(r["proteomics_score"], 3),
                    "druggability": _clean_num(r["druggability_score"], 3),
                    "safety_specificity": _clean_num(r["safety_specificity_score"], 3),
                }
                if ev_mode == "cell_line_and_patient"
                else {
                    "patient_grounding": _clean_num(r["patient_grounding_score"], 3),
                    "proteomics": _clean_num(r["proteomics_score"], 3),
                    "baseline_non_essential": _clean_num(r["baseline_non_ess_score"], 3),
                    "druggability": _clean_num(r["druggability_score"], 3),
                    "safety_specificity": _clean_num(r["safety_specificity_score"], 3),
                }
            )

            checklist = generate_target_checklist(
                gene=gene,
                subtype_slug=sub_slug,
                subtype_name=scfg["name"],
                evidence_mode=ev_mode,
                altered_lines=cl_info["altered_lines"],
                wt_lines=cl_info["wt_lines"],
                vital_ihc_max=_clean_num(r["vital_ihc_max"], 2),
                pan_essential_frac=float(r["pan_essential_frac"]),
                positive_controls=scfg.get("positive_control_targets", []),
            )

            target_dossiers.append(
                {
                    "subtype": sub_slug,
                    "subtype_name": scfg["name"],
                    "gene": gene,
                    "evidence_mode": ev_mode,
                    "is_positive_control": bool(r["is_positive_control"]),
                    "is_outline_preview": False,
                    "composite_score": float(r["composite_score"]),
                    "components": components,
                    "stats": {
                        "prostate_lines_altered_n": int(r["prostate_lines_alt_n"]),
                        "prostate_lines_wt_n": int(r["prostate_lines_wt_n"]),
                        "hedges_g": _clean_num(r["crispr_hedges_g"], 3),
                        "welch_p": _clean_num(r["crispr_welch_p"], 5),
                        "lineage_z": _clean_num(r["lineage_z"], 2),
                        "pan_essential_frac": _clean_num(r["pan_essential_frac"], 3),
                        "patient_expr_study": r["patient_expr_study"],
                        "patient_expr_diff": _clean_num(r["patient_expr_diff"], 3),
                        "patient_expr_welch_p": _clean_num(r["patient_expr_welch_p"], 6),
                        "patient_expr_fdr": _clean_num(r["patient_expr_fdr"], 6),
                        "patient_expr_n_alt": int(r["patient_expr_n_alt"]),
                        "patient_expr_n_wt": int(r["patient_expr_n_wt"]),
                        "cox_hr": _clean_num(r["cox_hr"], 3),
                        "logrank_p": _clean_num(r["logrank_p"], 5),
                        "survival_study": r["survival_study"],
                        "hpa_prostate_ihc_frac": _clean_num(r["hpa_prostate_ihc_frac"], 3),
                        "procan_prostate_detected": bool(r["procan_prostate_detected"]),
                        "rppa_diff": _clean_num(r["rppa_diff"], 3),
                        "vital_ihc_max": _clean_num(r["vital_ihc_max"], 2),
                        "vital_rna_max_ntpm": _clean_num(r["vital_rna_max_ntpm"], 1),
                        "ot_association_score": _clean_num(r["ot_association_score"], 3),
                        "chembl_max_phase": int(r["chembl_max_phase"]),
                        "clinvar_pathogenic_alleles": int(r["clinvar_pathogenic_alleles"]),
                    },
                    "trials_total": int(ct_info.get("total_count", 0)),
                    "trials_active": int(ct_info.get("active_count", 0)),
                    "trials": ct_info.get("trials", []),
                    "papers_total": int(ep_info.get("hit_count", 0)),
                    "papers": ep_info.get("papers", []),
                    "wetlab_checklist": checklist,
                }
            )

        sub_top_drugs: list[dict[str, Any]] = []
        for r in selected_d.iter_rows(named=True):
            dn = str(r["drug_name"])
            ct_info = ct_records.get(dn, {})
            ep_info = epmc_records.get(dn, {})
            targets_list = [t for t in str(r["targets"]).split(",") if t]
            live_active = int(ct_info.get("active_count", 0))
            live_total = int(ct_info.get("total_count", 0))

            # Refine trial status with live ClinicalTrials.gov data
            trial_status = str(r["trial_status"])
            if live_total == 0 and int(r["max_phase"]) >= 4 and not r["is_soc"]:
                trial_status = "Untested in Prostate (FDA Phase 4)"
            elif live_active > 0 and not r["is_soc"]:
                trial_status = f"Active Prostate Trials ({live_active} recruiting/active)"

            tags = [badge]
            if r["is_positive_control"] or r["is_soc"]:
                tags.append("CTRL")
            if int(r["max_phase"]) >= 4:
                tags.append("FDA-4")
            elif int(r["max_phase"]) >= 2:
                tags.append(f"PHASE-{int(r['max_phase'])}")
            if live_total == 0 and not r["is_soc"]:
                tags.append("UNTESTED")

            note_parts = []
            if targets_list:
                note_parts.append(f"targets: {', '.join(targets_list[:3])}")
            if _clean_num(r["gdsc_delta_ln_ic50"], 2) is not None:
                note_parts.append(f"GDSC dLN_IC50={r['gdsc_delta_ln_ic50']:+.2f}")
            elif _clean_num(r["gdsc_mean_z_score"], 2) is not None:
                note_parts.append(f"GDSC Z={r['gdsc_mean_z_score']:+.2f}")
            if r["mechanism_of_action"]:
                note_parts.append(str(r["mechanism_of_action"])[:60])

            sub_top_drugs.append(
                {
                    "drug": dn,
                    "slug": str(r["slug"]),
                    "score": float(r["composite_score"]),
                    "max_phase": int(r["max_phase"]),
                    "trial_status": trial_status,
                    "is_positive_control": bool(r["is_positive_control"] or r["is_soc"]),
                    "tags": tags,
                    "note": " · ".join(note_parts),
                }
            )

            components = (
                {
                    "gdsc_selectivity": _clean_num(r["gdsc_selectivity_score"], 3),
                    "target_grounding": _clean_num(r["target_grounding_score"], 3),
                    "clinical_maturity": _clean_num(r["clinical_maturity_score"], 3),
                    "novelty_safety": _clean_num(r["novelty_safety_score"], 3),
                }
                if ev_mode == "cell_line_and_patient"
                else {
                    "target_grounding": _clean_num(r["target_grounding_score"], 3),
                    "potency_and_gdsc_baseline": _clean_num(r["potency_baseline_score"], 3),
                    "clinical_maturity": _clean_num(r["clinical_maturity_score"], 3),
                    "novelty_safety": _clean_num(r["novelty_safety_score"], 3),
                }
            )

            checklist = generate_drug_checklist(
                drug=dn,
                targets=targets_list,
                max_phase=int(r["max_phase"]),
                trial_status=trial_status,
                subtype_slug=sub_slug,
                subtype_name=scfg["name"],
                evidence_mode=ev_mode,
                altered_lines=cl_info["altered_lines"],
                wt_lines=cl_info["wt_lines"],
                positive_controls=scfg.get("positive_control_drugs", []),
            )

            drug_dossiers.append(
                {
                    "subtype": sub_slug,
                    "subtype_name": scfg["name"],
                    "drug": dn,
                    "slug": str(r["slug"]),
                    "chembl_id": str(r["chembl_id"]),
                    "evidence_mode": ev_mode,
                    "is_positive_control": bool(r["is_positive_control"] or r["is_soc"]),
                    "is_outline_preview": False,
                    "max_phase": int(r["max_phase"]),
                    "trial_status": trial_status,
                    "targets": targets_list,
                    "mechanism_of_action": str(r["mechanism_of_action"]),
                    "composite_score": float(r["composite_score"]),
                    "components": components,
                    "stats": {
                        "gdsc_alt_n": int(r["gdsc_alt_n"]),
                        "gdsc_wt_n": int(r["gdsc_wt_n"]),
                        "gdsc_delta_ln_ic50": _clean_num(r["gdsc_delta_ln_ic50"], 3),
                        "gdsc_delta_auc": _clean_num(r["gdsc_delta_auc"], 3),
                        "gdsc_mean_z_score": _clean_num(r["gdsc_mean_z_score"], 3),
                    },
                    "trials_total": live_total,
                    "trials_active": live_active,
                    "trials": ct_info.get("trials", []),
                    "papers_total": int(ep_info.get("hit_count", 0)),
                    "papers": ep_info.get("papers", []),
                    "wetlab_checklist": checklist,
                }
            )

        subtype_summaries.append(
            {
                "slug": sub_slug,
                "name": scfg["name"],
                "short_name": scfg["short_name"],
                "evidence_mode": ev_mode,
                "badge": badge,
                "summary": scfg["summary"],
                "cohorts": scfg.get("primary_patient_cohorts", []),
                "n_cell_lines_altered": int(max(cl_info["n_crispr_altered"], cl_info["n_gdsc_altered"])),
                "n_cell_lines_wt": int(max(cl_info["n_crispr_wt"], cl_info["n_gdsc_wt"])),
                "altered_lines": cl_info["altered_lines"],
                "wt_lines": cl_info["wt_lines"],
                "n_patients_total": pt_total,
                "n_patients_altered": pt_altered,
                "top_targets": sub_top_targets,
                "top_drugs": sub_top_drugs,
            }
        )

    summary_payload = {
        "release_version": today_ver,
        "status": "live",
        "generated_at_utc": utc_now_iso(),
        "next_daily_publish_aest": "05:45 AEST (19:45 UTC)",
        "fingerprint_sha256": fingerprint,
        "qc_summary": {
            "status": qc["status"],
            "passed": qc["passed"],
            "total": qc["total"],
            "note": f"{qc['passed']}/{qc['total']} automated positive-control & safety gates verified.",
        },
        "counts": {
            "subtypes": len(subtype_summaries),
            "target_dossiers": len(target_dossiers),
            "drug_dossiers": len(drug_dossiers),
            "datasets_verified": len(manifest.get("sources", {})),
        },
        "subtypes": subtype_summaries,
    }

    provenance_sources = [
        {
            "name": k,
            "status": "INGESTED",
            "license": "Open",
            "sha256": str(v.get("sha256", ""))[:16] or f"records:{v.get('record_count', v.get('samples', ''))}",
            "url": str(v.get("url", "https://cancerplebs.com/methodology/")),
        }
        for k, v in sorted(manifest.get("sources", {}).items())
    ]
    provenance_payload = {
        "release_version": today_ver,
        "generated_at_utc": utc_now_iso(),
        "fingerprint_sha256": fingerprint,
        "git_sha": manifest.get("git_sha", "unknown"),
        "sources": provenance_sources,
    }

    (SITE_DATA_DIR / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    (SITE_DATA_DIR / "qc_report.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    (SITE_DATA_DIR / "provenance.json").write_text(json.dumps(provenance_payload, indent=2), encoding="utf-8")
    (SITE_DATA_DIR / "target_dossiers.json").write_text(json.dumps(target_dossiers, indent=2), encoding="utf-8")
    (SITE_DATA_DIR / "drug_dossiers.json").write_text(json.dumps(drug_dossiers, indent=2), encoding="utf-8")

    # Export bulk downloadable Parquet & compressed CSVs to site/public/downloads/
    all_t_path = SCORES_DIR / "all_targets.parquet"
    all_d_path = SCORES_DIR / "all_drugs.parquet"
    if all_t_path.exists():
        shutil.copy2(all_t_path, SITE_DOWNLOADS_DIR / "all_targets.parquet")
        csv_bytes = pl.read_parquet(all_t_path).write_csv().encode("utf-8")
        with gzip.open(SITE_DOWNLOADS_DIR / "all_targets.csv.gz", "wb") as gz:
            gz.write(csv_bytes)
    if all_d_path.exists():
        shutil.copy2(all_d_path, SITE_DOWNLOADS_DIR / "all_drugs.parquet")
        pl.read_parquet(all_d_path).write_csv(SITE_DOWNLOADS_DIR / "all_drugs.csv")
    shutil.copy2(SITE_DATA_DIR / "provenance.json", SITE_DOWNLOADS_DIR / "provenance.json")
    shutil.copy2(SITE_DATA_DIR / "qc_report.json", SITE_DOWNLOADS_DIR / "qc_report.json")

    return {
        "release_version": today_ver,
        "fingerprint_sha256": fingerprint,
        "target_dossiers": len(target_dossiers),
        "drug_dossiers": len(drug_dossiers),
        "qc_status": qc["status"],
    }
