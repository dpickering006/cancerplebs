"""ClinicalTrials.gov API v2 enrichment and 24-hour snapshot diffing."""

from __future__ import annotations

import json
from typing import Any

from pipeline.utils.http import request_json
from pipeline.utils.paths import ENRICH_DIR, configure_local_env, load_yaml
from pipeline.utils.provenance import utc_now_iso

TRIALS_SNAPSHOT_PATH = ENRICH_DIR / "clinical_trials.json"


def query_prostate_trials(term: str, *, page_size: int = 8) -> dict[str, Any]:
    """Query ClinicalTrials.gov v2 for prostate cancer trials matching a gene or drug term."""
    url = load_yaml("datasets.yaml")["apis"]["clinicaltrials_v2"]
    params = {
        "query.cond": "prostate cancer",
        "query.term": term,
        "pageSize": page_size,
        "countTotal": "true",
        "sort": "LastUpdatePostDate:desc",
    }
    try:
        data = request_json("GET", url, params=params, timeout=20.0, pause_seconds=0.12)
    except Exception:
        return {"term": term, "total_count": 0, "active_count": 0, "max_phase": 0, "trials": []}

    studies = data.get("studies") or []
    total = int(data.get("totalCount") or len(studies))
    trials: list[dict[str, Any]] = []
    active = 0
    max_phase = 0

    for st in studies:
        proto = st.get("protocolSection") or {}
        ident = proto.get("identificationModule") or {}
        stat = proto.get("statusModule") or {}
        design = proto.get("designModule") or {}
        nct = str(ident.get("nctId") or "")
        title = str(ident.get("briefTitle") or "")
        ov_status = str(stat.get("overallStatus") or "")
        last_upd = str((stat.get("lastUpdatePostDateStruct") or {}).get("date") or "")
        phases = design.get("phases") or []
        p_num = 0
        for p in phases:
            ps = str(p).upper()
            if "4" in ps:
                p_num = max(p_num, 4)
            elif "3" in ps:
                p_num = max(p_num, 3)
            elif "2" in ps:
                p_num = max(p_num, 2)
            elif "1" in ps:
                p_num = max(p_num, 1)
        max_phase = max(max_phase, p_num)
        if ov_status.upper() in ("RECRUITING", "ACTIVE_NOT_RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION"):
            active += 1
        if nct:
            trials.append(
                {
                    "nct_id": nct,
                    "title": title[:160],
                    "status": ov_status,
                    "phases": phases,
                    "last_update": last_upd,
                    "url": f"https://clinicaltrials.gov/study/{nct}",
                }
            )

    return {
        "term": term,
        "total_count": total,
        "active_count": active,
        "max_phase": max_phase,
        "trials": trials[:6],
    }


def refresh_clinical_trials(terms: list[str]) -> dict[str, Any]:
    """Refresh ClinicalTrials.gov records for all candidate terms and compute 24h diffs."""
    configure_local_env()
    prev: dict[str, Any] = {}
    if TRIALS_SNAPSHOT_PATH.exists():
        prev = json.loads(TRIALS_SNAPSHOT_PATH.read_text(encoding="utf-8")).get("records", {})

    new_records: dict[str, Any] = {}
    diffs: list[dict[str, Any]] = []

    unique_terms = sorted({t.strip().upper() for t in terms if t and len(t.strip()) >= 2})
    for term in unique_terms:
        rec = query_prostate_trials(term)
        new_records[term] = rec

        old_rec = prev.get(term)
        if old_rec:
            old_map = {t["nct_id"]: t for t in old_rec.get("trials", [])}
            for t in rec["trials"]:
                old_t = old_map.get(t["nct_id"])
                if old_t is None:
                    diffs.append({"term": term, "change": "new_trial", **t})
                elif old_t.get("status") != t.get("status") or old_t.get("last_update") != t.get("last_update"):
                    diffs.append(
                        {
                            "term": term,
                            "change": f"status:{old_t.get('status')}->{t.get('status')}",
                            **t,
                        }
                    )

    payload = {
        "updated_at_utc": utc_now_iso(),
        "terms_queried": len(unique_terms),
        "diffs_24h": diffs[:40],
        "records": new_records,
    }
    TRIALS_SNAPSHOT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"terms_queried": len(unique_terms), "diffs_24h": len(diffs)}
