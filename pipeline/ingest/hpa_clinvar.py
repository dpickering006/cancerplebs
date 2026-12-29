"""Human Protein Atlas (Prostate IHC + 44 Normal Tissues Safety) and NCBI ClinVar ingestion."""

from __future__ import annotations

import io
import zipfile
from typing import Any

import polars as pl

from pipeline.utils.http import download_file
from pipeline.utils.paths import DATA_PROCESSED, DATA_RAW, configure_local_env, load_yaml
from pipeline.utils.provenance import record_source


def _read_single_tsv_zip(zip_path) -> pl.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/") and not m.startswith("__MACOSX")]
        with zf.open(members[0]) as fh:
            return pl.read_csv(io.BytesIO(fh.read()), separator="\t", infer_schema_length=10000, ignore_errors=True)


def ingest_hpa_clinvar(*, force: bool = False) -> dict[str, Any]:
    """Ingest HPA prostate tumor IHC, 44-tissue normal IHC/RNA safety, and ClinVar gene summary."""
    configure_local_env()
    ds = load_yaml("datasets.yaml")
    scoring_cfg = load_yaml("scoring.yaml")
    vital_organs = {v.lower() for v in scoring_cfg["vital_organs"]}

    raw_dir = DATA_RAW / "hpa_clinvar"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. HPA Cancer IHC -> filter strictly to prostate cancer
    cancer_zip = raw_dir / "cancer_data.tsv.zip"
    record_source("hpa_cancer_ihc", download_file(ds["hpa"]["cancer_ihc"], cancer_zip, force=force))
    cancer_df = _read_single_tsv_zip(cancer_zip)
    cols_l = {c.lower(): c for c in cancer_df.columns}
    gene_c = cols_l.get("gene name", cols_l.get("gene", cancer_df.columns[1]))
    cancer_c = cols_l.get("cancer", cancer_df.columns[2])
    high_c = cols_l.get("high")
    med_c = cols_l.get("medium")
    low_c = cols_l.get("low")
    nd_c = cols_l.get("not detected")

    prostate_ihc = cancer_df.filter(
        pl.col(cancer_c).cast(pl.Utf8).str.to_lowercase().str.contains("prostate")
    )
    if high_c and med_c and low_c and nd_c:
        prostate_ihc = (
            prostate_ihc.with_columns(
                [
                    pl.col(gene_c).cast(pl.Utf8).str.to_uppercase().alias("gene"),
                    pl.col(high_c).cast(pl.Float64, strict=False).fill_null(0.0).alias("n_high"),
                    pl.col(med_c).cast(pl.Float64, strict=False).fill_null(0.0).alias("n_medium"),
                    pl.col(low_c).cast(pl.Float64, strict=False).fill_null(0.0).alias("n_low"),
                    pl.col(nd_c).cast(pl.Float64, strict=False).fill_null(0.0).alias("n_not_detected"),
                ]
            )
            .with_columns(
                (pl.col("n_high") + pl.col("n_medium") + pl.col("n_low") + pl.col("n_not_detected")).alias("n_patients")
            )
            .with_columns(
                pl.when(pl.col("n_patients") > 0)
                .then((pl.col("n_high") + pl.col("n_medium")) / pl.col("n_patients"))
                .otherwise(None)
                .alias("prostate_ihc_high_med_frac")
            )
            .group_by("gene")
            .agg(
                [
                    pl.col("prostate_ihc_high_med_frac").mean().alias("prostate_ihc_high_med_frac"),
                    pl.col("n_patients").sum().alias("hpa_ihc_patients"),
                ]
            )
        )
    prostate_ihc.write_parquet(DATA_PROCESSED / "hpa_prostate_ihc.parquet")

    # 2. HPA Normal IHC + Consensus RNA (vital-organ safety score!)
    norm_ihc_zip = raw_dir / "normal_ihc_data.tsv.zip"
    record_source("hpa_normal_ihc", download_file(ds["hpa"]["normal_ihc"], norm_ihc_zip, force=force))
    norm_ihc = _read_single_tsv_zip(norm_ihc_zip)
    ni_l = {c.lower(): c for c in norm_ihc.columns}
    ni_gene = ni_l.get("gene name", norm_ihc.columns[1])
    ni_tissue = ni_l.get("tissue", norm_ihc.columns[2])
    ni_level = ni_l.get("level", norm_ihc.columns[4])

    level_score_expr = (
        pl.when(pl.col(ni_level).cast(pl.Utf8).str.to_lowercase() == "high").then(1.0)
        .when(pl.col(ni_level).cast(pl.Utf8).str.to_lowercase() == "medium").then(0.6)
        .when(pl.col(ni_level).cast(pl.Utf8).str.to_lowercase() == "low").then(0.25)
        .otherwise(0.0)
    )
    ihc_safety = (
        norm_ihc.with_columns(
            [
                pl.col(ni_gene).cast(pl.Utf8).str.to_uppercase().alias("gene"),
                pl.col(ni_tissue).cast(pl.Utf8).str.to_lowercase().alias("tissue_lc"),
                level_score_expr.alias("level_num"),
            ]
        )
        .with_columns(pl.col("tissue_lc").is_in(list(vital_organs)).alias("is_vital"))
        .group_by("gene")
        .agg(
            [
                pl.col("level_num").filter(pl.col("is_vital")).max().alias("vital_ihc_max"),
                pl.col("level_num").filter(pl.col("is_vital")).mean().alias("vital_ihc_mean"),
                pl.col("level_num").mean().alias("all_normal_ihc_mean"),
            ]
        )
    )

    rna_zip = raw_dir / "rna_tissue_consensus.tsv.zip"
    record_source("hpa_rna_tissue_consensus", download_file(ds["hpa"]["rna_tissue_consensus"], rna_zip, force=force))
    rna_df = _read_single_tsv_zip(rna_zip)
    r_l = {c.lower(): c for c in rna_df.columns}
    r_gene = r_l.get("gene name", rna_df.columns[1])
    r_tissue = r_l.get("tissue", rna_df.columns[2])
    r_ntpm = r_l.get("ntpm", rna_df.columns[3])

    rna_safety = (
        rna_df.with_columns(
            [
                pl.col(r_gene).cast(pl.Utf8).str.to_uppercase().alias("gene"),
                pl.col(r_tissue).cast(pl.Utf8).str.to_lowercase().alias("tissue_lc"),
                pl.col(r_ntpm).cast(pl.Float64, strict=False).fill_null(0.0).alias("ntpm"),
            ]
        )
        .with_columns(
            [
                pl.col("tissue_lc").is_in(list(vital_organs)).alias("is_vital"),
                (pl.col("tissue_lc") == "prostate").alias("is_prostate"),
            ]
        )
        .group_by("gene")
        .agg(
            [
                pl.col("ntpm").filter(pl.col("is_vital")).max().alias("vital_rna_max_ntpm"),
                pl.col("ntpm").filter(pl.col("is_vital")).mean().alias("vital_rna_mean_ntpm"),
                pl.col("ntpm").filter(pl.col("is_prostate")).max().alias("prostate_normal_ntpm"),
                pl.col("ntpm").mean().alias("all_normal_rna_mean_ntpm"),
            ]
        )
    )

    normal_safety = rna_safety.join(ihc_safety, on="gene", how="full", coalesce=True)
    normal_safety.write_parquet(DATA_PROCESSED / "hpa_normal_safety.parquet")

    # 3. NCBI ClinVar gene-specific summary
    clinvar_txt = raw_dir / "gene_specific_summary.txt"
    record_source("clinvar_gene_summary", download_file(ds["clinvar"]["gene_summary"], clinvar_txt, force=force))
    # Skip comment header lines starting with # except the column header
    lines = clinvar_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
    header_line_idx = 0
    for i, line in enumerate(lines):
        if line.startswith("#Symbol") or line.startswith("Symbol"):
            header_line_idx = i
            break
    cleaned = "\n".join([lines[header_line_idx].lstrip("#")] + lines[header_line_idx + 1 :])
    cv_df = pl.read_csv(io.StringIO(cleaned), separator="\t", infer_schema_length=5000, ignore_errors=True)
    cv_l = {c.lower(): c for c in cv_df.columns}
    sym_c = cv_l.get("symbol", cv_df.columns[0])
    path_c = cv_l.get("alleles_reported_pathogenic_likely_pathogenic", cv_df.columns[4] if len(cv_df.columns) > 4 else cv_df.columns[-1])
    cv_out = cv_df.select(
        [
            pl.col(sym_c).cast(pl.Utf8).str.to_uppercase().alias("gene"),
            pl.col(path_c).cast(pl.Int64, strict=False).fill_null(0).alias("clinvar_pathogenic_alleles"),
        ]
    ).group_by("gene").agg(pl.col("clinvar_pathogenic_alleles").max())
    cv_out.write_parquet(DATA_PROCESSED / "clinvar_genes.parquet")

    return {
        "hpa_prostate_ihc_genes": len(prostate_ihc),
        "hpa_normal_safety_genes": len(normal_safety),
        "clinvar_genes": len(cv_out),
    }
