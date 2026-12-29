"""Unit tests for ClinicalTrials.gov, Europe PMC, and deterministic wet-lab checklists."""

from __future__ import annotations

from unittest.mock import patch

from pipeline.enrich.clinical_trials import query_prostate_trials
from pipeline.enrich.europe_pmc import query_europe_pmc
from pipeline.enrich.wetlab_protocol import generate_drug_checklist, generate_target_checklist


def test_query_prostate_trials_parsing() -> None:
    fake_resp = {
        "totalCount": 2,
        "studies": [
            {
                "protocolSection": {
                    "identificationModule": {"nctId": "NCT01234567", "briefTitle": "AKT inhibitor in mCRPC"},
                    "statusModule": {
                        "overallStatus": "RECRUITING",
                        "lastUpdatePostDateStruct": {"date": "2026-12-28"},
                    },
                    "designModule": {"phases": ["PHASE3"]},
                }
            }
        ],
    }
    with patch("pipeline.enrich.clinical_trials.request_json", return_value=fake_resp):
        res = query_prostate_trials("IPATASERTIB")
        assert res["total_count"] == 2
        assert res["active_count"] == 1
        assert res["max_phase"] == 3
        assert res["trials"][0]["nct_id"] == "NCT01234567"


def test_query_europe_pmc_parsing() -> None:
    fake_resp = {
        "hitCount": 42,
        "resultList": {
            "result": [
                {
                    "pmid": "39999999",
                    "doi": "10.1000/test",
                    "title": "PIK3CB inhibition in PTEN-deficient prostate cancer",
                    "journalTitle": "Cancer Discovery",
                    "pubYear": "2026",
                    "firstPublicationDate": "2026-12-20",
                }
            ]
        },
    }
    with patch("pipeline.enrich.europe_pmc.request_json", return_value=fake_resp):
        res = query_europe_pmc("PIK3CB")
        assert res["hit_count"] == 42
        assert res["papers"][0]["pmid"] == "39999999"
        assert "pubmed.ncbi.nlm.nih.gov/39999999" in res["papers"][0]["url"]


def test_wetlab_checklists_adapt_to_evidence_mode() -> None:
    cl_steps = generate_target_checklist(
        gene="PIK3CB",
        subtype_slug="pten-deficient",
        subtype_name="PTEN-Deficient mCRPC",
        evidence_mode="cell_line_and_patient",
        altered_lines=["LNCaP", "PC-3"],
        wt_lines=["22Rv1", "DU-145"],
        vital_ihc_max=0.75,
        pan_essential_frac=0.10,
        positive_controls=["AKT1"],
    )
    assert any("LNCaP, PC-3" in s for s in cl_steps)
    assert any("Safety watch-out" in s for s in cl_steps)

    pt_steps = generate_drug_checklist(
        drug="OLAPARIB",
        targets=["PARP1", "PARP2"],
        max_phase=4,
        trial_status="Approved / SOC",
        subtype_slug="spop-mutant",
        subtype_name="SPOP-Mutant",
        evidence_mode="patient_driven_no_cell_line_model",
        altered_lines=[],
        wt_lines=[],
        positive_controls=["ENZALUTAMIDE"],
    )
    assert any("organoids" in s.lower() for s in pt_steps)
