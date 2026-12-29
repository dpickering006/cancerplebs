"""Europe PMC REST API literature velocity, peer-reviewed citations, and 24h preprint/paper sweep."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from pipeline.utils.http import request_json
from pipeline.utils.paths import ENRICH_DIR, configure_local_env, load_yaml
from pipeline.utils.provenance import utc_now_iso

EPMC_SNAPSHOT_PATH = ENRICH_DIR / "europe_pmc.json"


def query_europe_pmc(term: str, *, page_size: int = 5) -> dict[str, Any]:
    """Query Europe PMC for prostate cancer papers mentioning a gene or drug."""
    url = load_yaml("datasets.yaml")["apis"]["europe_pmc"]
    q = f'("prostate cancer" OR "mCRPC" OR "NEPC") AND "{term}"'
    try:
        data = request_json(
            "GET",
            url,
            params={"query": q, "format": "json", "pageSize": page_size, "sort": "P_PDATE_D desc"},
            timeout=20.0,
            pause_seconds=0.10,
        )
    except Exception:
        return {"term": term, "hit_count": 0, "papers": []}

    hit_count = int(data.get("hitCount") or 0)
    papers: list[dict[str, Any]] = []
    for item in (data.get("resultList") or {}).get("result") or []:
        pmid = str(item.get("pmid") or "")
        doi = str(item.get("doi") or "")
        url_paper = (
            f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            if pmid
            else (f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/{item.get('source', 'MED')}/{item.get('id', '')}")
        )
        papers.append(
            {
                "pmid": pmid,
                "doi": doi,
                "title": str(item.get("title") or "")[:200],
                "journal": str(item.get("journalTitle") or item.get("bookOrReportDetails", {}).get("publisher", "") or "Preprint"),
                "year": str(item.get("pubYear") or ""),
                "first_pub_date": str(item.get("firstPublicationDate") or ""),
                "url": url_paper,
            }
        )
    return {"term": term, "hit_count": hit_count, "papers": papers[:5]}


def sweep_last_24h_prostate_papers(tracked_terms: list[str]) -> list[dict[str, Any]]:
    """Fetch prostate cancer papers & preprints published in the last 48h/24h matching tracked terms."""
    url = load_yaml("datasets.yaml")["apis"]["europe_pmc"]
    today = dt.datetime.now(dt.UTC).date()
    since = today - dt.timedelta(days=2)
    q = f'("prostate cancer" OR "castration-resistant prostate" OR "neuroendocrine prostate") AND FIRST_PDATE:[{since.isoformat()} TO {today.isoformat()}]'
    try:
        data = request_json(
            "GET",
            url,
            params={"query": q, "format": "json", "pageSize": 50, "sort": "P_PDATE_D desc"},
            timeout=25.0,
        )
    except Exception:
        return []

    term_set = {t.upper() for t in tracked_terms if len(t) >= 3}
    matches: list[dict[str, Any]] = []
    for item in (data.get("resultList") or {}).get("result") or []:
        title = str(item.get("title") or "")
        title_up = title.upper()
        matched = sorted([t for t in term_set if f" {t} " in f" {title_up} " or f" {t}-" in f" {title_up} "])
        pmid = str(item.get("pmid") or "")
        doi = str(item.get("doi") or "")
        url_paper = (
            f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            if pmid
            else (f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/{item.get('source', 'MED')}/{item.get('id', '')}")
        )
        matches.append(
            {
                "pmid": pmid,
                "doi": doi,
                "title": title[:200],
                "journal": str(item.get("journalTitle") or "Preprint"),
                "year": str(item.get("pubYear") or ""),
                "first_pub_date": str(item.get("firstPublicationDate") or ""),
                "matched_terms": matched[:5],
                "url": url_paper,
            }
        )
    # Prioritize papers matching our tracked genes/drugs first
    matches.sort(key=lambda x: (-len(x["matched_terms"]), x["first_pub_date"]), reverse=False)
    matches.sort(key=lambda x: len(x["matched_terms"]), reverse=True)
    return matches[:15]


def refresh_europe_pmc(terms: list[str]) -> dict[str, Any]:
    """Refresh Europe PMC citations for candidate terms and run 24h prostate paper sweep."""
    configure_local_env()
    unique_terms = sorted({t.strip().upper() for t in terms if t and len(t.strip()) >= 2})
    records: dict[str, Any] = {}
    for term in unique_terms:
        records[term] = query_europe_pmc(term)

    recent_papers = sweep_last_24h_prostate_papers(unique_terms)
    payload = {
        "updated_at_utc": utc_now_iso(),
        "terms_queried": len(unique_terms),
        "recent_prostate_papers": recent_papers,
        "records": records,
    }
    EPMC_SNAPSHOT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"terms_queried": len(unique_terms), "recent_prostate_papers": len(recent_papers)}
