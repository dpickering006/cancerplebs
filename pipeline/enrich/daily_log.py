"""Daily 24-hour Open Lab Log generator (/daily/YYYY-MM-DD) for 05:45 AEST publishing."""

from __future__ import annotations

import datetime as dt
import json
import math
import subprocess
from typing import Any

import polars as pl

from pipeline.utils.paths import (
    CELL_LINES_DIR,
    DATA_PROCESSED,
    ENRICH_DIR,
    PATIENTS_DIR,
    REPO_ROOT,
    SITE_DAILY_DIR,
    SITE_DATA_DIR,
    configure_local_env,
)
from pipeline.utils.provenance import utc_now_iso
from pipeline.utils.stats import bootstrap_direction_stability


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _git_commits_last_24h() -> list[str]:
    try:
        out = subprocess.check_output(
            ["git", "log", "--since=24 hours ago", "--pretty=format:%h %s"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return [line.strip() for line in out.splitlines() if line.strip()][:12]
    except Exception:
        return []


def _daily_robustness_spotlight(today: dt.date) -> dict[str, Any]:
    """Deterministic rotating 500x bootstrap stability check on 1 prioritized candidate per day."""
    dossiers_path = SITE_DATA_DIR / "target_dossiers.json"
    crispr_path = CELL_LINES_DIR / "prostate_crispr_effect.parquet"
    cl_path = DATA_PROCESSED / "cohorts" / "cell_line_subtypes.parquet"
    if not (dossiers_path.exists() and crispr_path.exists() and cl_path.exists()):
        return {
            "status": "pending_v1_data",
            "note": "Daily 500x bootstrap stability spotlight requires completed v1 multi-omic ingest.",
        }

    dossiers = json.loads(dossiers_path.read_text(encoding="utf-8"))
    cl_dossiers = [d for d in dossiers if d.get("evidence_mode") == "cell_line_and_patient" and not d.get("is_outline_preview")]
    if not cl_dossiers:
        return {"status": "no_cl_dossiers", "note": "No cell-line-backed dossiers available yet."}

    chosen = cl_dossiers[today.timetuple().tm_yday % len(cl_dossiers)]
    gene = str(chosen["gene"]).upper()
    sub = str(chosen["subtype"])
    expr_study = str((chosen.get("stats") or {}).get("patient_expr_study") or "")

    # Try human patient cohort mRNA 500x bootstrap first (high N, clinically grounded)
    pt_sub_path = DATA_PROCESSED / "cohorts" / "patient_subtypes.parquet"
    if expr_study and pt_sub_path.exists() and (PATIENTS_DIR / f"{expr_study}_mrna.parquet").exists():
        pt_sub = pl.read_parquet(pt_sub_path).filter(
            (pl.col("study_id") == expr_study) & (pl.col("subtype") == sub)
        )
        alt_s = set(pt_sub.filter(pl.col("status") == "altered")["sample_id"].to_list())
        wt_s = set(pt_sub.filter(pl.col("status") == "wt")["sample_id"].to_list())
        mrna = pl.read_parquet(PATIENTS_DIR / f"{expr_study}_mrna.parquet").filter(pl.col("gene") == gene)
        a_v = [float(r["value"]) for r in mrna.iter_rows(named=True) if r["sample_id"] in alt_s]
        w_v = [float(r["value"]) for r in mrna.iter_rows(named=True) if r["sample_id"] in wt_s]
        if len(a_v) >= 5 and len(w_v) >= 5:
            expect_neg = (sum(a_v) / len(a_v)) < (sum(w_v) / len(w_v))
            boot = bootstrap_direction_stability(a_v, w_v, expect_negative=expect_neg, n_boot=500, seed=today.toordinal())
            concord_pct = round(boot["direction_concordance"] * 100.0, 1)
            return _sanitize_json(
                {
                    "status": "completed",
                    "gene": gene,
                    "subtype": sub,
                    "cohort": expr_study,
                    "n_alt": len(a_v),
                    "n_wt": len(w_v),
                    **boot,
                    "note": (
                        f"500x patient-cohort bootstrap on {gene} in {sub} ({expr_study}, N_alt={len(a_v)}, N_wt={len(w_v)}): "
                        f"direction concordance = {concord_pct}% (95% CI delta Z [{boot['ci_low']}, {boot['ci_high']}])."
                    ),
                }
            )

    crispr = pl.read_parquet(crispr_path).filter(pl.col("gene") == gene)
    cl_sub = pl.read_parquet(cl_path).filter(pl.col("subtype") == sub)

    def _norm(s: str) -> str:
        return "".join(ch for ch in str(s).upper() if ch.isalnum())

    alt_keys = set()
    wt_keys = set()
    for r in cl_sub.iter_rows(named=True):
        ks = {str(r["model_id"]), str(r["broad_id"] or ""), _norm(r["model_name"])}
        if r["status"] == "altered":
            alt_keys.update(ks)
        elif r["status"] == "wt":
            wt_keys.update(ks)

    alt_v, wt_v = [], []
    for r in crispr.iter_rows(named=True):
        mk = str(r["model_key"])
        mk_h = _norm(mk.split("_")[0])
        if mk in alt_keys or mk_h in alt_keys:
            alt_v.append(float(r["gene_effect"]))
        elif mk in wt_keys or mk_h in wt_keys:
            wt_v.append(float(r["gene_effect"]))

    boot = bootstrap_direction_stability(alt_v, wt_v, expect_negative=True, n_boot=500, seed=today.toordinal())
    concord_pct = round(boot["direction_concordance"] * 100.0, 1) if boot["n_boot"] > 0 else None
    return _sanitize_json(
        {
            "status": "completed",
            "gene": gene,
            "subtype": sub,
            "n_alt": len(alt_v),
            "n_wt": len(wt_v),
            **boot,
            "note": (
                f"500x bootstrap stability check on {gene} ({sub}): direction concordance = {concord_pct}% "
                f"(95% CI delta [{boot['ci_low']}, {boot['ci_high']}]; N_alt={len(alt_v)}, N_wt={len(wt_v)})."
                if concord_pct is not None
                else f"Spotlighted {gene} ({sub}); insufficient cell-line replicates for two-group bootstrap."
            ),
        }
    )


def write_daily_log() -> dict[str, Any]:
    """Generate/update today's 24h lab log entry in site/src/data/daily/log_index.json."""
    configure_local_env()
    today = dt.datetime.now(dt.UTC).date()
    today_str = today.isoformat()

    ct_path = ENRICH_DIR / "clinical_trials.json"
    epmc_path = ENRICH_DIR / "europe_pmc.json"
    qc_path = SITE_DATA_DIR / "qc_report.json"

    ct_diffs = json.loads(ct_path.read_text(encoding="utf-8")).get("diffs_24h", []) if ct_path.exists() else []
    epmc_recent = json.loads(epmc_path.read_text(encoding="utf-8")).get("recent_prostate_papers", []) if epmc_path.exists() else []
    qc_status = json.loads(qc_path.read_text(encoding="utf-8")).get("status", "UNKNOWN") if qc_path.exists() else "UNKNOWN"

    commits = _git_commits_last_24h()
    spotlight = _daily_robustness_spotlight(today)

    activity: list[str] = [
        f"QC Gate status verified: {qc_status}.",
        f"Queried ClinicalTrials.gov v2 ({len(ct_diffs)} 24h trial status diffs) and Europe PMC ({len(epmc_recent)} recent prostate publications).",
        spotlight["note"],
    ]
    for c in commits:
        activity.append(f"Git commit (last 24h): {c}")

    headline = (
        f"Daily 24h update: {len(ct_diffs)} trial diffs, {len(epmc_recent)} recent prostate papers, QC {qc_status}"
    )
    summary = (
        f"Automated 24-hour refresh for cancerplebs.com ({today_str}). "
        f"Tracked {len(ct_diffs)} ClinicalTrials.gov updates and {len(epmc_recent)} recent Europe PMC prostate cancer papers/preprints. "
        f"All positive-control QC gates status: {qc_status}."
    )

    entry = {
        "date": today_str,
        "published_at_utc": utc_now_iso(),
        "schedule_note": "Scheduled daily publish: 05:45 AEST (UTC+10 / 19:45 UTC)",
        "headline": headline,
        "summary": summary,
        "trial_updates_24h": ct_diffs[:20],
        "paper_updates_24h": epmc_recent[:15],
        "robustness_spotlight": spotlight,
        "activity_24h": activity,
    }

    entry = _sanitize_json(entry)
    log_path = SITE_DAILY_DIR / "log_index.json"
    existing: list[dict[str, Any]] = []
    if log_path.exists():
        try:
            existing = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    existing = [_sanitize_json(e) for e in existing if e.get("date") != today_str]
    existing.insert(0, entry)
    existing = existing[:90]  # Keep 90-day rolling archive cleanly
    log_path.write_text(json.dumps(existing, indent=2, allow_nan=False), encoding="utf-8")
    return entry
