"""Ingest public de-identified prostate DNA cohorts (MSK-2024 + SVs, CPC-GENE WGS, mCSPC-2020)."""

from __future__ import annotations

from typing import Any

import polars as pl

from pipeline.ingest.cbioportal import (
    _fetch_clinical,
    _fetch_molecular_values,
    _fetch_mutations,
    _fetch_samples,
    _resolve_entrez_ids,
)
from pipeline.utils.http import request_json
from pipeline.utils.paths import DATA_PROCESSED, configure_local_env, load_yaml
from pipeline.utils.provenance import record_source

DNA_DIR = DATA_PROCESSED / "dna"

# Focused 260-gene prostate DNA panel (drivers, DNA repair, epigenetic, PI3K/WNT/AR/cell-cycle, druggable)
DNA_PANEL_GENES = sorted(
    {
        "AR", "TP53", "PTEN", "RB1", "SPOP", "FOXA1", "HOXB13", "ERG", "ETV1", "ETV4", "ETV5",
        "TMPRSS2", "SLC45A3", "MYC", "BRCA2", "BRCA1", "ATM", "CDK12", "PALB2", "CHEK2", "CHEK1",
        "ATR", "FANCA", "RAD51B", "RAD51C", "RAD51D", "BARD1", "BRIP1", "NBN", "MRE11", "MSH2",
        "MSH6", "MLH1", "PMS2", "POLE", "POLD1", "PIK3CA", "PIK3CB", "PIK3R1", "AKT1", "AKT2",
        "AKT3", "MTOR", "TSC1", "TSC2", "STK11", "APC", "CTNNB1", "RNF43", "ZNRF3", "AXIN1",
        "AXIN2", "KMT2C", "KMT2D", "KMT2A", "KDM6A", "KDM1A", "EZH2", "SUZ12", "ARID1A", "ARID1B",
        "ARID2", "SMARCA4", "SMARCB1", "PBRM1", "SETD2", "NSD1", "NSD2", "CHD1", "EP300", "CREBBP",
        "DNMT1", "DNMT3A", "TET2", "IDH1", "IDH2", "BRD4", "TRIM24", "DEK", "NCOA1", "NCOA2",
        "NCOA3", "NCOR1", "NCOR2", "ZBTB16", "ZFHX3", "MED12", "CDK4", "CDK6", "CDK7", "CDK9",
        "CCND1", "CCNE1", "CDKN1B", "CDKN2A", "CDKN2B", "CDKN2C", "MDM2", "MDM4", "AURKA", "PLK1",
        "WEE1", "PARP1", "PARP2", "POLQ", "WRN", "PRMT5", "MTAP", "BCL2", "BCL2L1", "MCL1",
        "BRAF", "RAF1", "KRAS", "HRAS", "NRAS", "NF1", "MAP2K1", "MAP2K4", "MAP3K1", "EGFR",
        "ERBB2", "ERBB3", "FGFR1", "FGFR2", "FGFR3", "MET", "IGF1R", "SRC", "JAK1", "JAK2",
        "STAT3", "SMO", "PTCH1", "NOTCH1", "NOTCH2", "ASCL1", "SOX2", "DLL3", "CHGA", "SYP",
        "NKX3-1", "KLK3", "FOLH1", "STEAP1", "TACSTD2", "CD276", "FASN", "ACLY", "SREBF1",
        "HDAC1", "HDAC2", "HDAC6", "XPO1", "HSP90AA1", "BIRC5", "TOP2A", "MKI67", "RAD21",
        "STAG2", "SMC1A", "SMC3", "SF3B1", "U2AF1", "SRSF2", "MYCN", "E2F1", "E2F3", "GATA2",
        "TBX3", "ODC1", "IMPDH2", "FKBP4", "ADRM1", "MAPK11", "PIK3CG", "PIK3CD", "PDPK1",
        "SGK1", "GSK3B", "FBXW7", "CUL3", "KEAP1", "NFE2L2", "VHL", "BAP1", "NF2", "LATS1",
        "LATS2", "YAP1", "WWTR1", "DDR2", "RET", "ALK", "ROS1", "NTRK1", "NTRK2", "NTRK3",
        "KIT", "PDGFRA", "PDGFRB", "KDR", "FLT3", "CSF1R", "BTK", "SYK", "ABL1", "BCR",
        "MUTYH", "RECQL4", "BLM", "ERCC2", "ERCC3", "ERCC4", "ERCC5", "XRCC2", "XRCC3",
        "SLX4", "RBBP8", "MDC1", "TP53BP1", "REV7", "MAD2L2", "SHLD1", "SHLD2", "SHLD3",
        "LIG4", "PRKDC", "XRCC5", "XRCC6", "FEN1", "APEX1", "UNG", "TDG", "MGMT", "ALKBH2",
    }
)


def _fetch_structural_variants(base_url: str, sv_profile_id: str, sample_ids: list[str]) -> pl.DataFrame:
    records: list[dict[str, Any]] = []
    for i in range(0, len(sample_ids), 400):
        batch = sample_ids[i : i + 400]
        try:
            res = request_json(
                "POST",
                f"{base_url}/structural-variant/fetch",
                json_body={"sampleMolecularIdentifiers": [{"molecularProfileId": sv_profile_id, "sampleId": s} for s in batch]},
                timeout=60.0,
                pause_seconds=0.12,
            )
        except Exception:
            continue
        for sv in res or []:
            records.append(
                {
                    "sample_id": str(sv.get("sampleId") or ""),
                    "patient_id": str(sv.get("patientId") or ""),
                    "site1_gene": str(sv.get("site1HugoSymbol") or "").upper(),
                    "site2_gene": str(sv.get("site2HugoSymbol") or "").upper(),
                    "sv_class": str(sv.get("class") or sv.get("eventInfo") or ""),
                    "event_info": str(sv.get("eventInfo") or ""),
                    "sv_status": str(sv.get("svStatus") or ""),
                    "site1_desc": str(sv.get("site1Description") or ""),
                    "site2_desc": str(sv.get("site2Description") or ""),
                }
            )
    if not records:
        return pl.DataFrame(
            {
                "sample_id": [], "patient_id": [], "site1_gene": [], "site2_gene": [],
                "sv_class": [], "event_info": [], "sv_status": [], "site1_desc": [], "site2_desc": [],
            }
        )
    return pl.DataFrame(records)


def ingest_dna_cohorts() -> dict[str, Any]:
    """Ingest MSK-2024 (2,260+SVs), CPC-GENE WGS (477), and mCSPC-2020 (424+SVs)."""
    configure_local_env()
    DNA_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml("datasets.yaml")["dna_cohorts"]
    base_url = cfg["base_url"]

    sym_to_entrez = _resolve_entrez_ids(base_url, DNA_PANEL_GENES)
    entrez_to_sym = {v: k for k, v in sym_to_entrez.items()}
    entrez_ids = sorted(entrez_to_sym.keys())

    summary: dict[str, Any] = {"panel_genes_resolved": len(sym_to_entrez), "studies": {}}

    for study_id, scfg in cfg["studies"].items():
        samples = _fetch_samples(base_url, study_id)
        sample_ids = [s["sample_id"] for s in samples]
        pl.DataFrame(samples).write_parquet(DNA_DIR / f"{study_id}_samples.parquet")

        clin_df = _fetch_clinical(base_url, study_id)
        clin_df.write_parquet(DNA_DIR / f"{study_id}_clinical.parquet")

        mut_df = pl.DataFrame()
        if scfg.get("mutation_profile"):
            mut_df = _fetch_mutations(base_url, scfg["mutation_profile"], sample_ids, entrez_ids)
            if len(mut_df) > 0:
                mut_df = mut_df.with_columns(
                    pl.when(pl.col("gene") == "")
                    .then(pl.col("entrez_id").replace_strict(entrez_to_sym, default=""))
                    .otherwise(pl.col("gene"))
                    .alias("gene")
                )
            mut_df.write_parquet(DNA_DIR / f"{study_id}_mutations.parquet")

        cna_df = pl.DataFrame()
        if scfg.get("cna_profile"):
            cna_df = _fetch_molecular_values(base_url, scfg["cna_profile"], sample_ids, entrez_to_sym)
            cna_df.write_parquet(DNA_DIR / f"{study_id}_cna.parquet")

        sv_df = pl.DataFrame()
        if scfg.get("sv_profile"):
            sv_df = _fetch_structural_variants(base_url, scfg["sv_profile"], sample_ids)
            sv_df.write_parquet(DNA_DIR / f"{study_id}_sv.parquet")

        st = {
            "samples": len(sample_ids),
            "mutations": len(mut_df),
            "cna_rows": len(cna_df),
            "sv_rows": len(sv_df),
        }
        summary["studies"][study_id] = st
        record_source(f"cbioportal_dna_{study_id}", {"url": f"{base_url}/studies/{study_id}", **st})

    return summary
