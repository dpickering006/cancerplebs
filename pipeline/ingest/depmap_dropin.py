"""Optional drop-in ingestion adapter for manually browser-downloaded Broad DepMap / PRISM CSVs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import polars as pl

from pipeline.utils.http import sha256_file
from pipeline.utils.paths import CELL_LINES_DIR, DATA_DROPIN, configure_local_env
from pipeline.utils.provenance import record_source


def ingest_depmap_dropin() -> dict[str, Any]:
    """Scan data/raw/dropin/ for optional Broad DepMap CRISPRGeneEffect.csv or PRISM CSVs."""
    configure_local_env()
    models_path = CELL_LINES_DIR / "prostate_models.parquet"
    broad_ids: set[str] = set()
    if models_path.exists():
        m = pl.read_parquet(models_path)
        if "broad_id" in m.columns:
            broad_ids = set(m["broad_id"].drop_nulls().to_list())

    summary: dict[str, Any] = {"crispr_dropin_rows": 0, "prism_dropin_rows": 0, "files_found": []}

    crispr_candidates = sorted(DATA_DROPIN.glob("*CRISPRGeneEffect*.csv"))
    if crispr_candidates and broad_ids:
        cpath: Path = crispr_candidates[-1]
        summary["files_found"].append(cpath.name)
        record_source(
            "depmap_crispr_dropin",
            {"path": str(cpath), "bytes": cpath.stat().st_size, "sha256": sha256_file(cpath)},
        )
        rows: list[dict[str, Any]] = []
        with cpath.open("r", encoding="utf-8", errors="ignore") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            genes = [h.split(" (")[0].strip().upper() for h in header[1:]]
            for row in reader:
                if not row or row[0].strip() not in broad_ids:
                    continue
                bid = row[0].strip()
                for g, val_s in zip(genes, row[1:]):
                    if val_s not in ("", "NA", "NaN"):
                        try:
                            rows.append({"broad_id": bid, "gene": g, "depmap_chronos": float(val_s)})
                        except ValueError:
                            pass
        if rows:
            pl.DataFrame(rows).write_parquet(CELL_LINES_DIR / "prostate_depmap_dropin_crispr.parquet")
            summary["crispr_dropin_rows"] = len(rows)

    prism_candidates = sorted(DATA_DROPIN.glob("*PRISM*.csv"))
    if prism_candidates and broad_ids:
        ppath: Path = prism_candidates[-1]
        summary["files_found"].append(ppath.name)
        record_source(
            "depmap_prism_dropin",
            {"path": str(ppath), "bytes": ppath.stat().st_size, "sha256": sha256_file(ppath)},
        )
        summary["prism_dropin_detected"] = ppath.name

    return summary
