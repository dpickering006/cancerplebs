"""cBioPortal REST API ingestion for SU2C-2019 mCRPC, NEPC-WCM-2016, TCGA-PRAD (+RPPA), and MSK-CDK12."""

from __future__ import annotations

from typing import Any

import polars as pl

from pipeline.utils.http import request_json
from pipeline.utils.paths import (
    CELL_LINES_DIR,
    DATA_PROCESSED,
    PATIENTS_DIR,
    configure_local_env,
    load_yaml,
)
from pipeline.utils.provenance import record_source


def _select_candidate_genes(max_genes: int = 1600) -> list[str]:
    """Build a focused, high-value gene panel covering drivers, controls, druggable & prostate-active genes."""
    subtypes_cfg = load_yaml("subtypes.yaml")["subtypes"]
    genes: set[str] = {
        "PTEN", "RB1", "TP53", "BRCA2", "BRCA1", "ATM", "CDK12", "PALB2", "CHEK2",
        "AR", "FOXA1", "HOXB13", "SPOP", "ERG", "ETV1", "ETV4", "TMPRSS2", "MYC",
        "PIK3CB", "PIK3CA", "AKT1", "AKT2", "AKT3", "MTOR", "EZH2", "AURKA", "BCL2",
        "CHGA", "SYP", "ASCL1", "SOX2", "DLL3", "NEUROD1", "INSM1", "ENO2", "NCAM1",
        "PARP1", "PARP2", "ATR", "WEE1", "POLQ", "CHEK1", "PRMT5", "RAD51", "WRN",
        "DEK", "TRIM24", "BRD4", "NCOA3", "EP300", "CREBBP", "SMARCA4", "SMARCA2",
        "CDK9", "CDK4", "CDK6", "CDK7", "CDK12", "NKX3-1", "KLK3", "FOLH1", "STEAP1",
        "TACSTD2", "B7H3", "CD276", "PSMA", "MKI67", "TOP2A", "BIRC5", "PLK1", "CCND1",
        "MDM2", "MDM4", "HDAC1", "HDAC2", "KDM1A", "LSD1", "NSD2", "KMT2D", "KMT2C",
        "CTNNB1", "APC", "RNF43", "ZNRF3", "BRAF", "KRAS", "HRAS", "NRAS", "EGFR",
        "ERBB2", "ERBB3", "FGFR1", "FGFR2", "FGFR3", "MET", "IGF1R", "SRC", "JAK1",
        "JAK2", "STAT3", "BCL2L1", "MCL1", "XPO1", "HSP90AA1", "FASN", "ACLY", "SREBF1",
    }
    for sub in subtypes_cfg.values():
        genes.update(g.upper() for g in sub.get("driver_genes", []))
        genes.update(g.upper() for g in sub.get("positive_control_targets", []))

    priority_genes = sorted(genes)
    extra: set[str] = set()

    # Add Open Targets prostate-associated targets & ChEMBL clinical drug targets
    ot_path = DATA_PROCESSED / "opentargets_targets.parquet"
    if ot_path.exists():
        ot = pl.read_parquet(ot_path).sort("ot_association_score", descending=True)
        extra.update(ot["gene"].head(500).to_list())

    chembl_path = DATA_PROCESSED / "chembl_drug_targets.parquet"
    if chembl_path.exists():
        ch = pl.read_parquet(chembl_path)
        extra.update(ch["target_gene"].unique().head(500).to_list())

    # Add top prostate-selective CRISPR dependencies from Sanger (excluding pan-essentials)
    crispr_path = CELL_LINES_DIR / "prostate_crispr_effect.parquet"
    pan_path = CELL_LINES_DIR / "gene_pan_essentiality.parquet"
    base_path = CELL_LINES_DIR / "crispr_non_prostate_baseline.parquet"
    if crispr_path.exists() and base_path.exists():
        cr = pl.read_parquet(crispr_path).group_by("gene").agg(
            [pl.col("gene_effect").mean().alias("p_mean"), pl.col("gene_effect").std().alias("p_sd")]
        )
        base = pl.read_parquet(base_path)
        joined = cr.join(base, on="gene", how="inner")
        if pan_path.exists():
            pan = pl.read_parquet(pan_path)
            joined = joined.join(pan.select(["gene", "pan_essential_frac"]), on="gene", how="left")
            joined = joined.filter(pl.col("pan_essential_frac").fill_null(0.0) <= 0.80)
        joined = joined.with_columns((pl.col("p_mean") - pl.col("non_prostate_mean")).alias("diff"))
        extra.update(joined.sort("diff").head(300)["gene"].to_list())
        extra.update(joined.sort("p_sd", descending=True).head(250)["gene"].to_list())

    priority_set = set(priority_genes)
    remaining = sorted(g for g in extra if g not in priority_set)
    return priority_genes + remaining[: max(0, max_genes - len(priority_genes))]


def _resolve_entrez_ids(base_url: str, gene_symbols: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for i in range(0, len(gene_symbols), 400):
        batch = gene_symbols[i : i + 400]
        try:
            res = request_json(
                "POST",
                f"{base_url}/genes/fetch",
                params={"geneIdType": "HUGO_GENE_SYMBOL"},
                json_body=batch,
                pause_seconds=0.1,
            )
            for item in res or []:
                sym = str(item.get("hugoGeneSymbol") or "").upper()
                eid = item.get("entrezGeneId")
                if sym and eid is not None:
                    mapping[sym] = int(eid)
        except Exception:
            continue
    return mapping


def _fetch_clinical(base_url: str, study_id: str) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for ctype in ("PATIENT", "SAMPLE"):
        try:
            data = request_json(
                "GET",
                f"{base_url}/studies/{study_id}/clinical-data",
                params={"clinicalDataType": ctype, "pageSize": 100000},
                pause_seconds=0.1,
            )
        except Exception:
            data = []
        for item in data or []:
            rows.append(
                {
                    "study_id": study_id,
                    "patient_id": str(item.get("patientId") or ""),
                    "sample_id": str(item.get("sampleId") or ""),
                    "clinical_type": ctype,
                    "attr_id": str(item.get("clinicalAttributeId") or ""),
                    "value": str(item.get("value") or ""),
                }
            )
    if not rows:
        return pl.DataFrame({"study_id": [], "patient_id": [], "sample_id": [], "clinical_type": [], "attr_id": [], "value": []})
    return pl.DataFrame(rows)


def _fetch_samples(base_url: str, study_id: str) -> list[dict[str, str]]:
    data = request_json(
        "GET",
        f"{base_url}/studies/{study_id}/samples",
        params={"pageSize": 10000},
        pause_seconds=0.1,
    )
    return [
        {"sample_id": str(s["sampleId"]), "patient_id": str(s["patientId"])}
        for s in (data or [])
        if s.get("sampleId")
    ]


def _fetch_mutations(base_url: str, profile_id: str, sample_ids: list[str], entrez_ids: list[int]) -> pl.DataFrame:
    records: list[dict[str, Any]] = []
    for i in range(0, len(entrez_ids), 400):
        e_batch = entrez_ids[i : i + 400]
        try:
            res = request_json(
                "POST",
                f"{base_url}/molecular-profiles/{profile_id}/mutations/fetch",
                params={"projection": "DETAILED"},
                json_body={"sampleIds": sample_ids, "entrezGeneIds": e_batch},
                timeout=60.0,
                pause_seconds=0.12,
            )
        except Exception:
            continue
        for m in res or []:
            gene_obj = m.get("gene") or {}
            sym = str(gene_obj.get("hugoGeneSymbol") or "").upper()
            records.append(
                {
                    "sample_id": str(m.get("sampleId") or ""),
                    "patient_id": str(m.get("patientId") or ""),
                    "entrez_id": int(m.get("entrezGeneId") or 0),
                    "gene": sym,
                    "mutation_type": str(m.get("mutationType") or ""),
                    "protein_change": str(m.get("proteinChange") or ""),
                    "mutation_status": str(m.get("mutationStatus") or ""),
                }
            )
    if not records:
        return pl.DataFrame(
            {"sample_id": [], "patient_id": [], "entrez_id": [], "gene": [], "mutation_type": [], "protein_change": [], "mutation_status": []}
        )
    return pl.DataFrame(records)


def _fetch_molecular_values(
    base_url: str,
    profile_id: str,
    sample_ids: list[str],
    entrez_to_symbol: dict[int, str],
) -> pl.DataFrame:
    entrez_ids = sorted(entrez_to_symbol.keys())
    records: list[dict[str, Any]] = []
    for i in range(0, len(entrez_ids), 250):
        e_batch = entrez_ids[i : i + 250]
        try:
            res = request_json(
                "POST",
                f"{base_url}/molecular-profiles/{profile_id}/molecular-data/fetch",
                json_body={"sampleIds": sample_ids, "entrezGeneIds": e_batch},
                timeout=60.0,
                pause_seconds=0.12,
            )
        except Exception:
            continue
        for item in res or []:
            val = item.get("value")
            if val is None:
                continue
            try:
                val_f = float(val)
            except (TypeError, ValueError):
                continue
            eid = int(item.get("entrezGeneId") or 0)
            sym = entrez_to_symbol.get(eid, "")
            if not sym:
                continue
            records.append(
                {
                    "sample_id": str(item.get("sampleId") or ""),
                    "patient_id": str(item.get("patientId") or ""),
                    "gene": sym,
                    "value": val_f,
                }
            )
    if not records:
        return pl.DataFrame({"sample_id": [], "patient_id": [], "gene": [], "value": []})
    return pl.DataFrame(records)


def ingest_cbioportal(*, max_genes: int = 1600) -> dict[str, Any]:
    """Ingest 4 primary/metastatic prostate cancer cohorts from cBioPortal REST API."""
    configure_local_env()
    cb_cfg = load_yaml("datasets.yaml")["cbioportal"]
    base_url = cb_cfg["base_url"]
    PATIENTS_DIR.mkdir(parents=True, exist_ok=True)

    candidate_genes = _select_candidate_genes(max_genes=max_genes)
    sym_to_entrez = _resolve_entrez_ids(base_url, candidate_genes)
    entrez_to_sym = {v: k for k, v in sym_to_entrez.items()}
    entrez_ids = sorted(entrez_to_sym.keys())

    summary: dict[str, Any] = {"genes_resolved": len(sym_to_entrez), "studies": {}}

    for study_id, scfg in cb_cfg["studies"].items():
        samples = _fetch_samples(base_url, study_id)
        sample_ids = [s["sample_id"] for s in samples]
        pl.DataFrame(samples).write_parquet(PATIENTS_DIR / f"{study_id}_samples.parquet")

        clin_df = _fetch_clinical(base_url, study_id)
        clin_df.write_parquet(PATIENTS_DIR / f"{study_id}_clinical.parquet")

        mut_df = pl.DataFrame()
        if scfg.get("mutation_profile"):
            mut_df = _fetch_mutations(base_url, scfg["mutation_profile"], sample_ids, entrez_ids)
            if len(mut_df) > 0:
                # Fill missing gene symbols via entrez map
                mut_df = mut_df.with_columns(
                    pl.when(pl.col("gene") == "")
                    .then(pl.col("entrez_id").replace_strict(entrez_to_sym, default=""))
                    .otherwise(pl.col("gene"))
                    .alias("gene")
                )
            mut_df.write_parquet(PATIENTS_DIR / f"{study_id}_mutations.parquet")

        cna_df = pl.DataFrame()
        if scfg.get("cna_profile"):
            cna_df = _fetch_molecular_values(base_url, scfg["cna_profile"], sample_ids, entrez_to_sym)
            cna_df.write_parquet(PATIENTS_DIR / f"{study_id}_cna.parquet")

        mrna_df = pl.DataFrame()
        if scfg.get("mrna_profile"):
            mrna_df = _fetch_molecular_values(base_url, scfg["mrna_profile"], sample_ids, entrez_to_sym)
            if len(mrna_df) == 0 and scfg.get("mrna_fallback_profile"):
                mrna_df = _fetch_molecular_values(base_url, scfg["mrna_fallback_profile"], sample_ids, entrez_to_sym)
            mrna_df.write_parquet(PATIENTS_DIR / f"{study_id}_mrna.parquet")

        rppa_df = pl.DataFrame()
        if scfg.get("rppa_profile"):
            rppa_df = _fetch_molecular_values(base_url, scfg["rppa_profile"], sample_ids, entrez_to_sym)
            rppa_df.write_parquet(PATIENTS_DIR / f"{study_id}_rppa.parquet")

        study_stats = {
            "samples": len(sample_ids),
            "clinical_rows": len(clin_df),
            "mutations": len(mut_df),
            "cna_rows": len(cna_df),
            "mrna_rows": len(mrna_df),
            "rppa_rows": len(rppa_df),
        }
        summary["studies"][study_id] = study_stats
        record_source(f"cbioportal_{study_id}", {"url": f"{base_url}/studies/{study_id}", **study_stats})

    return summary
