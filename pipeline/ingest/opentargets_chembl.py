"""Open Targets Platform v4 GraphQL & EMBL-EBI ChEMBL v3 drug-target ingestion."""

from __future__ import annotations

from typing import Any

import polars as pl

from pipeline.utils.http import request_json
from pipeline.utils.paths import DATA_PROCESSED, configure_local_env, load_yaml
from pipeline.utils.provenance import record_source

OT_TARGETS_QUERY = """
query DiseaseTargets($efoId: String!, $index: Int!, $size: Int!) {
  disease(efoId: $efoId) {
    id
    name
    associatedTargets(page: {index: $index, size: $size}) {
      count
      rows {
        score
        target {
          id
          approvedSymbol
          tractability {
            modality
            label
            value
          }
          safetyLiabilities {
            event
          }
        }
      }
    }
  }
}
"""

OT_DRUGS_QUERY = """
query DiseaseKnownDrugs($efoId: String!) {
  disease(efoId: $efoId) {
    id
    drugAndClinicalCandidates {
      count
      rows {
        maxClinicalStage
        drug {
          id
          name
          drugType
          maximumClinicalStage
          mechanismsOfAction {
            rows {
              mechanismOfAction
              targets {
                approvedSymbol
              }
            }
          }
        }
      }
    }
  }
}
"""

OT_DRUG_SEARCH_QUERY = """
query SearchDrug($q: String!) {
  search(queryString: $q, entityNames: ["drug"], page: {index: 0, size: 1}) {
    hits {
      id
      name
    }
  }
}
"""


def _fetch_ot_targets(endpoint: str, disease_ids: list[str], max_pages_per_disease: int = 4) -> pl.DataFrame:
    rows: dict[str, dict[str, Any]] = {}
    for did in disease_ids:
        for page_idx in range(max_pages_per_disease):
            res = request_json(
                "POST",
                endpoint,
                json_body={
                    "query": OT_TARGETS_QUERY,
                    "variables": {"efoId": did, "index": page_idx, "size": 250},
                },
                pause_seconds=0.15,
            )
            disease = (res.get("data") or {}).get("disease")
            if not disease:
                break
            assoc = disease.get("associatedTargets") or {}
            page_rows = assoc.get("rows") or []
            if not page_rows:
                break
            for item in page_rows:
                t = item.get("target") or {}
                sym = str(t.get("approvedSymbol") or "").upper()
                if not sym:
                    continue
                score = float(item.get("score") or 0.0)
                tract = t.get("tractability") or []
                sm_tract = any(x.get("modality") == "SM" and x.get("value") for x in tract)
                ab_tract = any(x.get("modality") == "AB" and x.get("value") for x in tract)
                protac_tract = any(x.get("modality") == "PR" and x.get("value") for x in tract)
                clin_prec = any("Clinical Precedence" in str(x.get("label", "")) and x.get("value") for x in tract)
                safety_events = len(t.get("safetyLiabilities") or [])

                prev = rows.get(sym)
                if prev is None or score > prev["ot_association_score"]:
                    rows[sym] = {
                        "gene": sym,
                        "ensembl_id": t.get("id"),
                        "ot_association_score": score,
                        "ot_disease_id": did,
                        "tractable_sm": sm_tract,
                        "tractable_ab": ab_tract,
                        "tractable_protac": protac_tract,
                        "tractable_clinical_precedence": clin_prec,
                        "ot_safety_liabilities": safety_events,
                    }
            if len(page_rows) < 250:
                break

    if not rows:
        return pl.DataFrame(
            {
                "gene": [], "ensembl_id": [], "ot_association_score": [], "ot_disease_id": [],
                "tractable_sm": [], "tractable_ab": [], "tractable_protac": [],
                "tractable_clinical_precedence": [], "ot_safety_liabilities": [],
            }
        )
    return pl.DataFrame(list(rows.values()))


def _stage_to_phase(stage: str | None) -> int:
    s = str(stage or "").upper()
    if "APPROVAL" in s or "PHASE_4" in s:
        return 4
    if "PHASE_3" in s:
        return 3
    if "PHASE_2" in s:
        return 2
    if "PHASE_1" in s or "EARLY_PHASE" in s:
        return 1
    return 0


def _fetch_ot_known_drugs(endpoint: str, disease_ids: list[str]) -> pl.DataFrame:
    records: list[dict[str, Any]] = []
    for did in disease_ids:
        res = request_json(
            "POST",
            endpoint,
            json_body={
                "query": OT_DRUGS_QUERY,
                "variables": {"efoId": did},
            },
            pause_seconds=0.15,
        )
        disease = (res.get("data") or {}).get("disease")
        if not disease or not disease.get("drugAndClinicalCandidates"):
            continue
        dc = disease["drugAndClinicalCandidates"]
        for r in dc.get("rows") or []:
            drug = r.get("drug") or {}
            dname = str(drug.get("name") or "").strip().upper()
            if not dname:
                continue
            d_phase = _stage_to_phase(r.get("maxClinicalStage"))
            m_phase = max(d_phase, _stage_to_phase(drug.get("maximumClinicalStage")))
            moa_rows = (drug.get("mechanismsOfAction") or {}).get("rows") or []
            for mr in moa_rows:
                moa = str(mr.get("mechanismOfAction") or "")
                for tgt in mr.get("targets") or []:
                    gsym = str(tgt.get("approvedSymbol") or "").strip().upper()
                    if not gsym:
                        continue
                    records.append(
                        {
                            "disease_id": did,
                            "chembl_id": str(drug.get("id") or ""),
                            "drug_name": dname,
                            "target_gene": gsym,
                            "disease_phase": d_phase,
                            "max_phase": m_phase,
                            "is_approved": m_phase >= 4,
                            "drug_type": str(drug.get("drugType") or ""),
                            "mechanism_of_action": moa,
                        }
                    )

    if not records:
        return pl.DataFrame(
            {
                "drug_name": [], "target_gene": [], "chembl_id": [],
                "prostate_ot_max_phase": [], "max_phase": [], "is_approved": [],
                "mechanism_of_action": [], "drug_type": [],
            }
        )
    return (
        pl.DataFrame(records)
        .group_by(["drug_name", "target_gene"])
        .agg(
            [
                pl.col("chembl_id").first(),
                pl.col("disease_phase").max().alias("prostate_ot_max_phase"),
                pl.col("max_phase").max().alias("max_phase"),
                pl.col("is_approved").any().alias("is_approved"),
                pl.col("mechanism_of_action").first(),
                pl.col("drug_type").first(),
            ]
        )
    )


def _fetch_chembl_approved_mechanisms(chembl_base: str, max_pages: int = 2) -> pl.DataFrame:
    """Pull ChEMBL Phase 3-4 clinical drug mechanisms (FDA-approved & Phase 3 -> targets) fast via REST."""
    mech_rows: list[dict[str, Any]] = []
    for page in range(max_pages):
        offset = page * 1000
        try:
            data = request_json(
                "GET",
                f"{chembl_base}/mechanism.json",
                params={"max_phase__gte": 3, "limit": 1000, "offset": offset},
                timeout=20.0,
                max_retries=2,
                pause_seconds=0.1,
            )
        except Exception:
            break
        mechs = data.get("mechanisms") or []
        if not mechs:
            break
        for m in mechs:
            mol_id = m.get("molecule_chembl_id")
            tgt_id = m.get("target_chembl_id")
            if not mol_id or not tgt_id:
                continue
            mech_rows.append(
                {
                    "molecule_chembl_id": str(mol_id),
                    "target_chembl_id": str(tgt_id),
                    "mechanism_of_action": str(m.get("mechanism_of_action") or ""),
                    "action_type": str(m.get("action_type") or ""),
                    "max_phase": int(float(m["max_phase"])) if m.get("max_phase") is not None else 0,
                }
            )
        if not (data.get("page_meta") or {}).get("next"):
            break

    if not mech_rows:
        return pl.DataFrame(
            {
                "molecule_chembl_id": [], "drug_name": [], "target_gene": [],
                "mechanism_of_action": [], "action_type": [], "max_phase": [],
            }
        )

    mech_df = pl.DataFrame(mech_rows).filter(pl.col("max_phase") >= 3)
    mol_ids = mech_df["molecule_chembl_id"].unique().to_list()
    tgt_ids = mech_df["target_chembl_id"].unique().to_list()

    mol_names: dict[str, tuple[str, int]] = {}
    for i in range(0, len(mol_ids), 200):
        batch = ",".join(mol_ids[i : i + 200])
        try:
            res = request_json(
                "GET",
                f"{chembl_base}/molecule.json",
                params={"molecule_chembl_id__in": batch, "limit": 500},
                timeout=20.0,
                max_retries=2,
                pause_seconds=0.05,
            )
            for mol in res.get("molecules") or []:
                mid = mol.get("molecule_chembl_id")
                pname = mol.get("pref_name")
                mp = int(float(mol["max_phase"])) if mol.get("max_phase") is not None else 0
                if mid and pname:
                    mol_names[str(mid)] = (str(pname).strip().upper(), mp)
        except Exception:
            continue

    tgt_genes: dict[str, list[str]] = {}
    for i in range(0, len(tgt_ids), 200):
        batch = ",".join(tgt_ids[i : i + 200])
        try:
            res = request_json(
                "GET",
                f"{chembl_base}/target.json",
                params={"target_chembl_id__in": batch, "limit": 500},
                timeout=20.0,
                max_retries=2,
                pause_seconds=0.05,
            )
            for tgt in res.get("targets") or []:
                if tgt.get("organism") != "Homo sapiens":
                    continue
                tid = str(tgt.get("target_chembl_id") or "")
                syms: set[str] = set()
                for comp in tgt.get("target_components") or []:
                    for syn in comp.get("target_component_synonyms") or []:
                        if syn.get("syn_type") == "GENE_SYMBOL" and syn.get("component_synonym"):
                            syms.add(str(syn["component_synonym"]).strip().upper())
                if tid and syms:
                    tgt_genes[tid] = sorted(syms)
        except Exception:
            continue

    resolved: list[dict[str, Any]] = []
    for row in mech_df.iter_rows(named=True):
        m_info = mol_names.get(row["molecule_chembl_id"])
        genes = tgt_genes.get(row["target_chembl_id"])
        if not m_info or not genes:
            continue
        dname, mp = m_info
        for g in genes:
            resolved.append(
                {
                    "molecule_chembl_id": row["molecule_chembl_id"],
                    "drug_name": dname,
                    "target_gene": g,
                    "mechanism_of_action": row["mechanism_of_action"],
                    "action_type": row["action_type"],
                    "max_phase": max(mp, int(row["max_phase"])),
                }
            )

    if not resolved:
        return pl.DataFrame(
            {
                "molecule_chembl_id": [], "drug_name": [], "target_gene": [],
                "mechanism_of_action": [], "action_type": [], "max_phase": [],
            }
        )
    return (
        pl.DataFrame(resolved)
        .group_by(["drug_name", "target_gene"])
        .agg(
            [
                pl.col("molecule_chembl_id").first(),
                pl.col("mechanism_of_action").first(),
                pl.col("action_type").first(),
                pl.col("max_phase").max(),
            ]
        )
    )


def ingest_opentargets_chembl() -> dict[str, Any]:
    """Ingest Open Targets prostate target/drug evidence and ChEMBL Phase 2-4 repurposing mechanisms."""
    configure_local_env()
    apis = load_yaml("datasets.yaml")["apis"]

    ot_targets = _fetch_ot_targets(apis["opentargets_graphql"], apis["opentargets_disease_ids"])
    ot_targets.write_parquet(DATA_PROCESSED / "opentargets_targets.parquet")
    record_source("opentargets_targets", {"url": apis["opentargets_graphql"], "record_count": len(ot_targets)})

    ot_drugs = _fetch_ot_known_drugs(apis["opentargets_graphql"], apis["opentargets_disease_ids"])
    ot_drugs.write_parquet(DATA_PROCESSED / "opentargets_drugs.parquet")
    record_source("opentargets_drugs", {"url": apis["opentargets_graphql"], "record_count": len(ot_drugs)})

    chembl_df = _fetch_chembl_approved_mechanisms(apis["chembl_base"])
    chembl_df.write_parquet(DATA_PROCESSED / "chembl_drug_targets.parquet")
    record_source("chembl_mechanisms", {"url": apis["chembl_base"], "record_count": len(chembl_df)})

    return {
        "opentargets_targets": len(ot_targets),
        "opentargets_drug_target_pairs": len(ot_drugs),
        "chembl_clinical_drug_target_pairs": len(chembl_df),
    }
