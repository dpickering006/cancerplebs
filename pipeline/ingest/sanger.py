"""Sanger Cell Model Passports, Project Score CRISPR, Mutations, RNA-seq, and ProCan Proteomics."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from pipeline.utils.http import download_file
from pipeline.utils.paths import CELL_LINES_DIR, DATA_RAW, configure_local_env, load_yaml
from pipeline.utils.provenance import record_source


def _find_col(cols: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _select_prostate_models(model_csv: Path) -> pl.DataFrame:
    df = pl.read_csv(model_csv, infer_schema_length=10000, ignore_errors=True)
    tissue_col = _find_col(df.columns, ["tissue", "tissue_status"])
    ctype_col = _find_col(df.columns, ["cancer_type", "cancer_type_detail"])
    id_col = _find_col(df.columns, ["model_id", "SIDM"])
    name_col = _find_col(df.columns, ["model_name", "cell_line_name"])
    broad_col = _find_col(df.columns, ["BROAD_ID", "broad_id", "depmap_id"])

    if not id_col or not name_col:
        raise RuntimeError(f"Unexpected model_list columns: {df.columns[:15]}")

    cond = pl.lit(False)
    if tissue_col:
        cond = cond | pl.col(tissue_col).cast(pl.Utf8).str.to_lowercase().str.contains("prostate")
    if ctype_col:
        cond = cond | pl.col(ctype_col).cast(pl.Utf8).str.to_lowercase().str.contains("prostate")

    prostate = df.filter(cond)
    keep = [c for c in [id_col, name_col, broad_col, tissue_col, ctype_col, _find_col(df.columns, ["cancer_type_detail"]), _find_col(df.columns, ["sample_site"]), _find_col(df.columns, ["gender"])] if c]
    out = prostate.select(keep).unique(subset=[id_col])
    rename_map = {id_col: "model_id", name_col: "model_name"}
    if broad_col:
        rename_map[broad_col] = "broad_id"
    if tissue_col:
        rename_map[tissue_col] = "tissue"
    if ctype_col:
        rename_map[ctype_col] = "cancer_type"
    return out.rename(rename_map)


def _ingest_binary_dep(zip_path: Path, prostate_ids: set[str], prostate_names: set[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Parse Sanger binaryDepScores.tsv.zip -> pan-cancer pan_essential_frac + prostate binary deps."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/") and not m.startswith("__MACOSX")]
        target_member = next((m for m in members if m.endswith((".tsv", ".csv", ".txt"))), members[0])
        with zf.open(target_member) as fh:
            text_io = io.TextIOWrapper(fh, encoding="utf-8", errors="ignore")
            delim = "\t" if target_member.endswith((".tsv", ".txt")) else ","
            reader = csv.reader(text_io, delimiter=delim)
            header = next(reader)
            col_names = [h.strip() for h in header]
            prostate_idxs = [
                i for i, c in enumerate(col_names[1:], start=1)
                if c in prostate_ids or c.upper() in prostate_names
            ]
            non_prostate_idxs = [
                i for i in range(1, len(col_names)) if i not in set(prostate_idxs)
            ]

            pan_rows: list[dict[str, Any]] = []
            prostate_rows: list[dict[str, Any]] = []

            for row in reader:
                if not row or not row[0].strip():
                    continue
                gene = row[0].strip().upper()
                np_vals = []
                for idx in non_prostate_idxs:
                    if idx < len(row) and row[idx] not in ("", "NA", "NaN"):
                        try:
                            np_vals.append(float(row[idx]))
                        except ValueError:
                            pass
                n_np = len(np_vals)
                pan_frac = float(sum(1 for v in np_vals if v > 0.5) / n_np) if n_np > 0 else float("nan")
                pan_rows.append({"gene": gene, "non_prostate_n": n_np, "pan_essential_frac": pan_frac})

                for idx in prostate_idxs:
                    if idx < len(row) and row[idx] not in ("", "NA", "NaN"):
                        try:
                            val = float(row[idx])
                            prostate_rows.append({"gene": gene, "cell_col": col_names[idx], "is_essential": val})
                        except ValueError:
                            pass

    pan_df = pl.DataFrame(pan_rows) if pan_rows else pl.DataFrame({"gene": [], "non_prostate_n": [], "pan_essential_frac": []})
    pros_df = pl.DataFrame(prostate_rows) if prostate_rows else pl.DataFrame({"gene": [], "cell_col": [], "is_essential": []})
    return pan_df, pros_df


def _ingest_essentiality_matrices(
    zip_path: Path,
    prostate_ids: set[str],
    prostate_names: set[str],
    broad_ids: set[str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stream Sanger essentiality_matrices.zip (Chronos/scaled gene effect) with low RAM."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/") and not m.startswith("__MACOSX")]
        # Prefer continuous scaled/chronos/bayesian gene-effect matrix over binary
        def _rank_member(m: str) -> tuple[int, int]:
            ml = m.lower()
            if "chronos" in ml or "gene_effect" in ml:
                return (0, len(m))
            if "scaled" in ml or "fold_change" in ml or "logfc" in ml or "ceres" in ml or "clean" in ml:
                return (1, len(m))
            if "score" in ml and "binary" not in ml:
                return (2, len(m))
            if "binary" in ml:
                return (9, len(m))
            return (5, len(m))

        data_members = [m for m in members if m.lower().endswith((".tsv", ".csv", ".txt"))]
        if not data_members:
            raise RuntimeError(f"No tabular files found in {zip_path}: {members}")
        data_members.sort(key=_rank_member)
        chosen = data_members[0]

        with zf.open(chosen) as fh:
            text_io = io.TextIOWrapper(fh, encoding="utf-8", errors="ignore")
            first_line = text_io.readline()
            delim = "\t" if first_line.count("\t") >= first_line.count(",") else ","
            header = [h.strip().strip('"') for h in next(csv.reader([first_line], delimiter=delim))]

            # Detect orientation:
            # Orientation A: rows = genes, columns = models (e.g., gene, SIDM001, SIDM002...)
            # Orientation B: long tidy format (model_id, gene_symbol, score)
            header_lower = [h.lower() for h in header]
            is_tidy = (
                any(k in header_lower for k in ("model_id", "sanger_model_id", "depmap_id"))
                and any(k in header_lower for k in ("gene_symbol", "gene", "symbol", "hgnc_symbol"))
            )

            prostate_rows: list[dict[str, Any]] = []
            baseline_rows: list[dict[str, Any]] = []

            if is_tidy:
                m_idx = next(i for i, h in enumerate(header_lower) if h in ("model_id", "sanger_model_id", "depmap_id"))
                g_idx = next(i for i, h in enumerate(header_lower) if h in ("gene_symbol", "gene", "symbol", "hgnc_symbol"))
                val_idx = next(
                    (i for i, h in enumerate(header_lower) if any(k in h for k in ("chronos", "scaled", "score", "effect", "fc"))),
                    len(header) - 1,
                )
                np_sum: dict[str, float] = {}
                np_sq: dict[str, float] = {}
                np_cnt: dict[str, int] = {}
                for row in csv.reader(text_io, delimiter=delim):
                    if len(row) <= max(m_idx, g_idx, val_idx):
                        continue
                    mid = row[m_idx].strip()
                    gene = row[g_idx].strip().upper()
                    try:
                        val = float(row[val_idx])
                    except ValueError:
                        continue
                    if not np.isfinite(val):
                        continue
                    if mid in prostate_ids or mid in broad_ids or mid.upper() in prostate_names:
                        prostate_rows.append({"gene": gene, "model_key": mid, "gene_effect": val, "source_file": chosen})
                    else:
                        np_sum[gene] = np_sum.get(gene, 0.0) + val
                        np_sq[gene] = np_sq.get(gene, 0.0) + val * val
                        np_cnt[gene] = np_cnt.get(gene, 0) + 1
                for gene, cnt in np_cnt.items():
                    mean = np_sum[gene] / cnt
                    var = max(0.0, (np_sq[gene] / cnt) - mean * mean)
                    baseline_rows.append(
                        {"gene": gene, "non_prostate_n": cnt, "non_prostate_mean": mean, "non_prostate_sd": float(np.sqrt(var))}
                    )
            else:
                # Wide matrix: rows = genes, cols = models (skip leading metadata columns)
                start_col = 1
                if len(header) > 2 and header_lower[1] in ("gene_id", "symbol", "gene_symbol", "entrez_id"):
                    start_col = 2
                gene_col_idx = 1 if (start_col == 2 and "symbol" in header_lower[1]) else 0

                def _is_prostate_col(col: str) -> bool:
                    c_up = col.upper()
                    if col in prostate_ids or col in broad_ids or c_up in prostate_names:
                        return True
                    # Match prefixes like "LNCaP-Clone-FGC_PROSTATE" or "SIDM00123"
                    head = col.split("_")[0].strip()
                    return head in prostate_ids or head in broad_ids or head.upper() in prostate_names

                p_idxs = [i for i in range(start_col, len(header)) if _is_prostate_col(header[i])]
                np_idxs = [i for i in range(start_col, len(header)) if i not in set(p_idxs)]

                for row in csv.reader(text_io, delimiter=delim):
                    if len(row) <= gene_col_idx:
                        continue
                    gene = row[gene_col_idx].strip().strip('"').upper()
                    if not gene or gene in ("NA", "NAN"):
                        continue
                    # Handle "GENE (1234)" format
                    if " (" in gene:
                        gene = gene.split(" (")[0].strip()

                    np_vals = []
                    for idx in np_idxs:
                        if idx < len(row) and row[idx] not in ("", "NA", "NaN"):
                            try:
                                v = float(row[idx])
                                if np.isfinite(v):
                                    np_vals.append(v)
                            except ValueError:
                                pass
                    if np_vals:
                        arr = np.asarray(np_vals, dtype=float)
                        baseline_rows.append(
                            {
                                "gene": gene,
                                "non_prostate_n": int(len(arr)),
                                "non_prostate_mean": float(np.mean(arr)),
                                "non_prostate_sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                            }
                        )
                    for idx in p_idxs:
                        if idx < len(row) and row[idx] not in ("", "NA", "NaN"):
                            try:
                                v = float(row[idx])
                                if np.isfinite(v):
                                    prostate_rows.append(
                                        {
                                            "gene": gene,
                                            "model_key": header[idx],
                                            "gene_effect": v,
                                            "source_file": chosen,
                                        }
                                    )
                            except ValueError:
                                pass

    pros_df = pl.DataFrame(prostate_rows) if prostate_rows else pl.DataFrame({"gene": [], "model_key": [], "gene_effect": [], "source_file": []})
    base_df = pl.DataFrame(baseline_rows) if baseline_rows else pl.DataFrame({"gene": [], "non_prostate_n": [], "non_prostate_mean": [], "non_prostate_sd": []})
    return pros_df, base_df


def _stream_filter_zip_by_models(
    zip_path: Path,
    prostate_ids: set[str],
    prostate_names: set[str],
    *,
    model_col_candidates: list[str],
    keep_cols_candidates: list[str] | None = None,
) -> pl.DataFrame:
    """Line-stream a large Sanger zip CSV/TSV filtering strictly to prostate models."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/") and not m.startswith("__MACOSX")]
        target = next((m for m in members if m.lower().endswith((".csv", ".tsv", ".txt"))), members[0])
        with zf.open(target) as fh:
            text_io = io.TextIOWrapper(fh, encoding="utf-8", errors="ignore")
            first_line = text_io.readline()
            delim = "\t" if first_line.count("\t") >= first_line.count(",") else ","
            header = [h.strip().strip('"') for h in next(csv.reader([first_line], delimiter=delim))]
            m_col = _find_col(header, model_col_candidates)
            if not m_col:
                raise RuntimeError(f"Model column not found in {zip_path}:{target}; header={header[:15]}")
            m_idx = header.index(m_col)

            if keep_cols_candidates:
                keep_idxs = [header.index(c) for c in header if c.lower() in {k.lower() for k in keep_cols_candidates}]
                if m_idx not in keep_idxs:
                    keep_idxs.insert(0, m_idx)
            else:
                keep_idxs = list(range(len(header)))
            keep_names = [header[i] for i in keep_idxs]

            rows: list[list[str]] = []
            for row in csv.reader(text_io, delimiter=delim):
                if len(row) <= m_idx:
                    continue
                mid = row[m_idx].strip()
                if mid in prostate_ids or mid.upper() in prostate_names:
                    rows.append([row[i] if i < len(row) else "" for i in keep_idxs])

    if not rows:
        return pl.DataFrame({c: [] for c in keep_names})
    return pl.DataFrame(rows, schema=keep_names, orient="row")


def ingest_sanger(*, force: bool = False, cleanup_raw: bool = False) -> dict[str, Any]:
    """Download and stream-slice Sanger CMP / Project Score / ProCan proteomics into prostate Parquet."""
    configure_local_env()
    ds = load_yaml("datasets.yaml")["sanger"]
    raw_dir = DATA_RAW / "sanger"
    raw_dir.mkdir(parents=True, exist_ok=True)
    CELL_LINES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model list
    model_path = raw_dir / "model_list_latest.csv"
    m_meta = download_file(ds["model_list"], model_path, force=force)
    record_source("sanger_model_list", m_meta)
    prostate_models = _select_prostate_models(model_path)
    prostate_models.write_parquet(CELL_LINES_DIR / "prostate_models.parquet")

    prostate_ids = set(prostate_models["model_id"].drop_nulls().to_list())
    prostate_names = {str(n).upper() for n in prostate_models["model_name"].drop_nulls().to_list()}
    broad_ids = set(prostate_models["broad_id"].drop_nulls().to_list()) if "broad_id" in prostate_models.columns else set()

    # 2. Binary dependency scores (pan-essentiality + prostate binary deps)
    bin_path = raw_dir / "binaryDepScores.tsv.zip"
    b_meta = download_file(ds["binary_dep_scores"], bin_path, force=force)
    record_source("sanger_binary_dep_scores", b_meta)
    pan_df, pros_bin_df = _ingest_binary_dep(bin_path, prostate_ids, prostate_names)
    pan_df.write_parquet(CELL_LINES_DIR / "gene_pan_essentiality.parquet")
    pros_bin_df.write_parquet(CELL_LINES_DIR / "prostate_binary_dep.parquet")

    # 3. Continuous CRISPR essentiality matrices (241 MB)
    ess_path = raw_dir / "essentiality_matrices.zip"
    e_meta = download_file(ds["essentiality_matrices"], ess_path, force=force)
    record_source("sanger_essentiality_matrices", e_meta)
    pros_crispr, np_baseline = _ingest_essentiality_matrices(ess_path, prostate_ids, prostate_names, broad_ids)
    pros_crispr.write_parquet(CELL_LINES_DIR / "prostate_crispr_effect.parquet")
    np_baseline.write_parquet(CELL_LINES_DIR / "crispr_non_prostate_baseline.parquet")

    # 4. Mutations (112 MB -> prostate-only Parquet)
    mut_path = raw_dir / "mutations_all_20230202.zip"
    mut_meta = download_file(ds["mutations"], mut_path, force=force)
    record_source("sanger_mutations", mut_meta)
    pros_muts = _stream_filter_zip_by_models(
        mut_path,
        prostate_ids,
        prostate_names,
        model_col_candidates=["model_id", "sanger_model_id", "model_name"],
        keep_cols_candidates=[
            "model_id", "model_name", "gene_symbol", "effect", "protein_mutation",
            "rna_mutation", "vaf", "cancer_driver", "coding",
        ],
    )
    pros_muts.write_parquet(CELL_LINES_DIR / "prostate_mutations.parquet")

    # 5. ProCan-DepMapSanger Mass-Spec Proteomics (949 lines -> prostate-only Parquet)
    prot_path = raw_dir / "Proteomics_20221214.zip"
    prot_meta = download_file(ds["procan_proteomics"], prot_path, force=force)
    record_source("sanger_procan_proteomics", prot_meta)
    pros_prot = _stream_filter_zip_by_models(
        prot_path,
        prostate_ids,
        prostate_names,
        model_col_candidates=["model_id", "sanger_model_id", "model_name"],
        keep_cols_candidates=["model_id", "model_name", "symbol", "gene_symbol", "uniprot_id", "protein_intensity", "zscore"],
    )
    pros_prot.write_parquet(CELL_LINES_DIR / "prostate_procan_proteomics.parquet")

    # 6. Streamed RNA-seq (940 MB -> prostate-only Parquet, optionally cleaned up immediately)
    rna_path = raw_dir / "rnaseq_all_20220624.zip"
    rna_meta = download_file(ds["rnaseq"], rna_path, force=force, timeout=600.0)
    record_source("sanger_rnaseq", rna_meta)
    pros_rna = _stream_filter_zip_by_models(
        rna_path,
        prostate_ids,
        prostate_names,
        model_col_candidates=["model_id", "sanger_model_id", "model_name"],
        keep_cols_candidates=["model_id", "model_name", "gene_symbol", "symbol", "tpm", "fpkm", "read_count"],
    )
    pros_rna.write_parquet(CELL_LINES_DIR / "prostate_rnaseq.parquet")

    if cleanup_raw:
        for p in (ess_path, mut_path, prot_path, rna_path):
            p.unlink(missing_ok=True)

    return {
        "prostate_models": len(prostate_models),
        "pan_essential_genes": len(pan_df),
        "prostate_crispr_rows": len(pros_crispr),
        "prostate_mutation_rows": len(pros_muts),
        "prostate_proteomics_rows": len(pros_prot),
        "prostate_rnaseq_rows": len(pros_rna),
    }
