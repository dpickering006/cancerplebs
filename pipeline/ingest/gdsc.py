"""Sanger GDSC1 & GDSC2 pharmacological dose-response ingestion (streaming openpyxl)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import polars as pl

from pipeline.utils.http import download_file
from pipeline.utils.paths import CELL_LINES_DIR, DATA_RAW, configure_local_env, load_yaml
from pipeline.utils.provenance import record_source


def _parse_gdsc_xlsx(
    xlsx_path: Path,
    dataset_label: str,
    prostate_sanger_ids: set[str],
    prostate_names_norm: set[str],
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active
    ws.reset_dimensions()
    rows_iter = ws.iter_rows(values_only=True)
    header = [str(c).strip() if c is not None else "" for c in next(rows_iter)]
    idx = {h.upper(): i for i, h in enumerate(header)}

    def _get(row: tuple[Any, ...], key: str) -> Any:
        pos = idx.get(key)
        return row[pos] if pos is not None and pos < len(row) else None

    prostate_records: list[dict[str, Any]] = []
    drug_ic50_pan: dict[str, list[float]] = {}

    for row in rows_iter:
        drug_raw = _get(row, "DRUG_NAME")
        if not drug_raw:
            continue
        drug = str(drug_raw).strip().upper()
        ln_ic50 = _get(row, "LN_IC50")
        auc = _get(row, "AUC")
        z_score = _get(row, "Z_SCORE")
        try:
            ln_ic50_f = float(ln_ic50) if ln_ic50 is not None else float("nan")
            auc_f = float(auc) if auc is not None else float("nan")
            z_f = float(z_score) if z_score is not None else float("nan")
        except (TypeError, ValueError):
            continue

        if np.isfinite(ln_ic50_f):
            drug_ic50_pan.setdefault(drug, []).append(ln_ic50_f)

        sid = str(_get(row, "SANGER_MODEL_ID") or "").strip()
        cname = str(_get(row, "CELL_LINE_NAME") or "").strip()
        cname_norm = cname.upper().replace("-", "").replace("_", "").replace(" ", "")

        if sid in prostate_sanger_ids or cname_norm in prostate_names_norm:
            prostate_records.append(
                {
                    "dataset": dataset_label,
                    "drug_name": drug,
                    "drug_id": str(_get(row, "DRUG_ID") or ""),
                    "putative_target": str(_get(row, "PUTATIVE_TARGET") or ""),
                    "pathway_name": str(_get(row, "PATHWAY_NAME") or ""),
                    "sanger_model_id": sid,
                    "cell_line_name": cname,
                    "ln_ic50": ln_ic50_f,
                    "auc": auc_f,
                    "z_score": z_f,
                }
            )
    wb.close()
    return prostate_records, drug_ic50_pan


def ingest_gdsc(*, force: bool = False) -> dict[str, Any]:
    """Download GDSC1 & GDSC2 dose-response spreadsheets and extract prostate + pan-cancer baselines."""
    configure_local_env()
    ds = load_yaml("datasets.yaml")["gdsc"]
    raw_dir = DATA_RAW / "gdsc"
    raw_dir.mkdir(parents=True, exist_ok=True)

    models_path = CELL_LINES_DIR / "prostate_models.parquet"
    if not models_path.exists():
        raise FileNotFoundError("Run Sanger ingestion first to generate prostate_models.parquet.")
    models = pl.read_parquet(models_path)
    prostate_sanger_ids = set(models["model_id"].drop_nulls().to_list())
    prostate_names_norm = {
        str(n).upper().replace("-", "").replace("_", "").replace(" ", "")
        for n in models["model_name"].drop_nulls().to_list()
    }

    all_prostate: list[dict[str, Any]] = []
    pan_map: dict[tuple[str, str], list[float]] = {}

    for label, key, fname in [
        ("GDSC1", "gdsc1_dose_response", "GDSC1_fitted_dose_response_27Oct23.xlsx"),
        ("GDSC2", "gdsc2_dose_response", "GDSC2_fitted_dose_response_27Oct23.xlsx"),
    ]:
        dest = raw_dir / fname
        meta = download_file(ds[key], dest, force=force)
        record_source(f"gdsc_{label.lower()}", meta)
        recs, pan_ic50 = _parse_gdsc_xlsx(dest, label, prostate_sanger_ids, prostate_names_norm)
        all_prostate.extend(recs)
        for drug, vals in pan_ic50.items():
            pan_map[(label, drug)] = vals

    pros_df = pl.DataFrame(all_prostate) if all_prostate else pl.DataFrame(
        {
            "dataset": [], "drug_name": [], "drug_id": [], "putative_target": [],
            "pathway_name": [], "sanger_model_id": [], "cell_line_name": [],
            "ln_ic50": [], "auc": [], "z_score": [],
        }
    )
    pros_df.write_parquet(CELL_LINES_DIR / "prostate_gdsc.parquet")

    base_rows = []
    for (label, drug), vals in pan_map.items():
        arr = np.asarray(vals, dtype=float)
        base_rows.append(
            {
                "dataset": label,
                "drug_name": drug,
                "pan_n": int(len(arr)),
                "pan_mean_ln_ic50": float(np.mean(arr)),
                "pan_sd_ln_ic50": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            }
        )
    base_df = pl.DataFrame(base_rows) if base_rows else pl.DataFrame(
        {"dataset": [], "drug_name": [], "pan_n": [], "pan_mean_ln_ic50": [], "pan_sd_ln_ic50": []}
    )
    base_df.write_parquet(CELL_LINES_DIR / "gdsc_drug_baselines.parquet")

    return {
        "prostate_gdsc_rows": len(pros_df),
        "unique_prostate_drugs": int(pros_df["drug_name"].n_unique()) if len(pros_df) > 0 else 0,
        "unique_prostate_lines": int(pros_df["cell_line_name"].n_unique()) if len(pros_df) > 0 else 0,
    }
