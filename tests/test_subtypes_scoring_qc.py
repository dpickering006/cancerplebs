"""Synthetic integration tests for subtype classification, scoring, pan-essentiality, and QC gates."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from pipeline.cohorts import subtypes as cohorts_mod
from pipeline.qc import gates as qc_mod
from pipeline.scoring import drugs as drugs_mod
from pipeline.scoring import targets as targets_mod


def _seed_synthetic_workspace(tmp_path: Path, monkeypatch, *, corrupt_controls: bool = False) -> None:
    cl_dir = tmp_path / "cell_lines"
    pt_dir = tmp_path / "patients"
    coh_dir = tmp_path / "cohorts"
    sc_dir = tmp_path / "scores"
    for d in (cl_dir, pt_dir, coh_dir, sc_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Patch module paths cleanly
    for mod in (cohorts_mod, targets_mod, drugs_mod):
        if hasattr(mod, "CELL_LINES_DIR"):
            monkeypatch.setattr(mod, "CELL_LINES_DIR", cl_dir)
        if hasattr(mod, "PATIENTS_DIR"):
            monkeypatch.setattr(mod, "PATIENTS_DIR", pt_dir)
        if hasattr(mod, "DATA_PROCESSED"):
            monkeypatch.setattr(mod, "DATA_PROCESSED", tmp_path)
        if hasattr(mod, "COHORTS_DIR"):
            monkeypatch.setattr(mod, "COHORTS_DIR", coh_dir)
        if hasattr(mod, "SCORES_DIR"):
            monkeypatch.setattr(mod, "SCORES_DIR", sc_dir)
    monkeypatch.setattr(qc_mod, "COHORTS_DIR", coh_dir)
    monkeypatch.setattr(qc_mod, "SCORES_DIR", sc_dir)
    monkeypatch.setattr(qc_mod, "QC_REPORT_PATH", tmp_path / "qc_report.json")

    # 1. Prostate models (note: 0 SPOP-mutant lines!)
    pl.DataFrame(
        {
            "model_id": ["SIDM1", "SIDM2", "SIDM3", "SIDM4", "SIDM5"],
            "model_name": ["LNCaP", "PC-3", "22Rv1", "DU-145", "NCI-H660"],
            "broad_id": ["ACH-1", "ACH-2", "ACH-3", "ACH-4", "ACH-5"],
            "tissue": ["Prostate"] * 5,
            "cancer_type": ["Prostate Carcinoma"] * 5,
        }
    ).write_parquet(cl_dir / "prostate_models.parquet")

    pl.DataFrame(
        {
            "model_id": ["SIDM1", "SIDM2", "SIDM5"],
            "gene_symbol": ["PTEN", "PTEN", "RB1"],
            "effect": ["nonsense", "frameshift", "nonsense"],
        }
    ).write_parquet(cl_dir / "prostate_mutations.parquet")

    # 2. CRISPR gene effect + pan-essentiality (150 filler genes + controls + pan-essential artifact RPL1)
    genes = [f"GENE{i}" for i in range(150)] + ["AR", "FOXA1", "PIK3CB", "EZH2", "SYP", "CHGA", "PARP1", "RPL1"]
    crispr_rows = []
    base_rows = []
    pan_rows = []
    for g in genes:
        if g == "RPL1":
            pan_rows.append({"gene": g, "non_prostate_n": 300, "pan_essential_frac": 0.96})
            base_rows.append({"gene": g, "non_prostate_n": 300, "non_prostate_mean": -1.5, "non_prostate_sd": 0.1})
            vals = [-1.8, -1.9, -1.7, -1.6, -1.8]
        elif g in ("AR", "FOXA1") and not corrupt_controls:
            pan_rows.append({"gene": g, "non_prostate_n": 300, "pan_essential_frac": 0.02})
            base_rows.append({"gene": g, "non_prostate_n": 300, "non_prostate_mean": 0.05, "non_prostate_sd": 0.15})
            vals = [-1.3, -0.2, -1.1, -0.1, -0.1]
        elif g == "PIK3CB" and not corrupt_controls:
            pan_rows.append({"gene": g, "non_prostate_n": 300, "pan_essential_frac": 0.05})
            base_rows.append({"gene": g, "non_prostate_n": 300, "non_prostate_mean": -0.05, "non_prostate_sd": 0.15})
            vals = [-1.2, -1.1, 0.0, 0.05, 0.0]
        else:
            pan_rows.append({"gene": g, "non_prostate_n": 300, "pan_essential_frac": 0.05})
            base_rows.append({"gene": g, "non_prostate_n": 300, "non_prostate_mean": 0.0, "non_prostate_sd": 0.2})
            vals = [0.0, 0.02, -0.01, 0.01, 0.0]
        for mid, v in zip(["SIDM1", "SIDM2", "SIDM3", "SIDM4", "SIDM5"], vals):
            crispr_rows.append({"gene": g, "model_key": mid, "gene_effect": v, "source_file": "synth"})

    pl.DataFrame(crispr_rows).write_parquet(cl_dir / "prostate_crispr_effect.parquet")
    pl.DataFrame(base_rows).write_parquet(cl_dir / "crispr_non_prostate_baseline.parquet")
    pl.DataFrame(pan_rows).write_parquet(cl_dir / "gene_pan_essentiality.parquet")

    # 3. GDSC drug sensitivity (IPATASERTIB sensitive in PTEN-null SIDM1/2, OLAPARIB present)
    pl.DataFrame(
        {
            "dataset": ["GDSC2"] * 8,
            "drug_name": ["IPATASERTIB"] * 4 + ["OLAPARIB"] * 4,
            "drug_id": ["1"] * 4 + ["2"] * 4,
            "putative_target": ["AKT1, AKT2"] * 4 + ["PARP1, PARP2"] * 4,
            "pathway_name": ["PI3K/MTOR"] * 4 + ["Genome integrity"] * 4,
            "sanger_model_id": ["SIDM1", "SIDM2", "SIDM3", "SIDM4"] * 2,
            "cell_line_name": ["LNCaP", "PC-3", "22Rv1", "DU-145"] * 2,
            "ln_ic50": ([-1.5, -1.3, 1.4, 1.6] if not corrupt_controls else [2.0, 2.0, 2.0, 2.0]) + [0.1, 0.2, 0.3, 0.4],
            "auc": ([0.35, 0.40, 0.85, 0.88] if not corrupt_controls else [0.9, 0.9, 0.9, 0.9]) + [0.6, 0.6, 0.7, 0.7],
            "z_score": ([-1.6, -1.4, 0.5, 0.6] if not corrupt_controls else [1.5, 1.5, 1.5, 1.5]) + [-0.5, -0.4, 0.0, 0.1],
        }
    ).write_parquet(cl_dir / "prostate_gdsc.parquet")

    # 4. ChEMBL clinical drug targets (include OLAPARIB -> PARP1, IPATASERTIB -> AKT1)
    pl.DataFrame(
        {
            "molecule_chembl_id": ["CHEMBL1", "CHEMBL2"],
            "drug_name": ["OLAPARIB", "IPATASERTIB"],
            "target_gene": ["PARP1", "AKT1"],
            "mechanism_of_action": ["PARP inhibitor", "AKT inhibitor"],
            "action_type": ["INHIBITOR", "INHIBITOR"],
            "max_phase": [4, 3],
        }
    ).write_parquet(tmp_path / "chembl_drug_targets.parquet")

    # 5. Synthetic TCGA-PRAD (SPOP vs ERG mutual exclusivity) + NEPC-WCM-2016 (EZH2, SYP, CHGA upregulated)
    tcga_samples = [f"TCGA-{i}" for i in range(60)]
    pl.DataFrame({"sample_id": tcga_samples, "patient_id": tcga_samples}).write_parquet(
        pt_dir / "prad_tcga_pan_can_atlas_2018_samples.parquet"
    )
    pl.DataFrame(
        {
            "sample_id": tcga_samples[:15] + tcga_samples[15:30],
            "patient_id": tcga_samples[:15] + tcga_samples[15:30],
            "entrez_id": [1] * 30,
            "gene": ["SPOP"] * 15 + ["PTEN"] * 15,
            "mutation_type": ["Missense_Mutation"] * 15 + ["Nonsense_Mutation"] * 15,
            "protein_change": ["F133V"] * 15 + ["R130*"] * 15,
            "mutation_status": ["Somatic"] * 30,
        }
    ).write_parquet(pt_dir / "prad_tcga_pan_can_atlas_2018_mutations.parquet")

    # ERG high strictly in samples 20..50 (0 overlap with SPOP 0..14!) unless corrupted
    erg_rows = []
    for i, sid in enumerate(tcga_samples):
        val = (2.5 if (20 <= i < 50) else -0.8) if not corrupt_controls else (2.5 if i < 20 else -0.8)
        erg_rows.append({"sample_id": sid, "patient_id": sid, "gene": "ERG", "value": val})
        erg_rows.append({"sample_id": sid, "patient_id": sid, "gene": "PARP1", "value": 1.2 if i < 15 else 0.0})
    pl.DataFrame(erg_rows).write_parquet(pt_dir / "prad_tcga_pan_can_atlas_2018_mrna.parquet")

    nepc_samples = [f"NEPC-{i}" for i in range(20)]
    pl.DataFrame({"sample_id": nepc_samples, "patient_id": nepc_samples}).write_parquet(
        pt_dir / "nepc_wcm_2016_samples.parquet"
    )
    pl.DataFrame(
        {
            "study_id": ["nepc_wcm_2016"] * 20,
            "patient_id": nepc_samples,
            "sample_id": nepc_samples,
            "clinical_type": ["SAMPLE"] * 20,
            "attr_id": ["DISEASE_CODE"] * 20,
            "value": ["CRPC-NE"] * 10 + ["CRPC-Adeno"] * 10,
        }
    ).write_parquet(pt_dir / "nepc_wcm_2016_clinical.parquet")

    nepc_mrna = []
    for i, sid in enumerate(nepc_samples):
        is_ne = i < 10
        for mk in ("EZH2", "SYP", "CHGA"):
            v = (2.2 + 0.1 * (i % 3) if is_ne else -0.9 + 0.1 * (i % 3)) if not corrupt_controls else 0.0
            nepc_mrna.append({"sample_id": sid, "patient_id": sid, "gene": mk, "value": v})
    pl.DataFrame(nepc_mrna).write_parquet(pt_dir / "nepc_wcm_2016_mrna.parquet")


def test_end_to_end_subtypes_scoring_and_qc_pass(tmp_path: Path, monkeypatch) -> None:
    _seed_synthetic_workspace(tmp_path, monkeypatch, corrupt_controls=False)

    coh = cohorts_mod.run_cohort_harmonization()
    assert coh["cell_lines"]["pten-deficient"]["evidence_mode"] == "cell_line_and_patient"
    assert coh["cell_lines"]["spop-mutant"]["evidence_mode"] == "patient_driven_no_cell_line_model"

    targets_mod.score_targets()
    drugs_mod.score_drugs()

    # Pan-essential RPL1 must be excluded from Top 15 novel targets
    t_pten = pl.read_parquet(tmp_path / "scores" / "targets_pten-deficient.parquet")
    top15 = t_pten.filter(~pl.col("pan_essential_artifact")).head(15)["gene"].to_list()
    assert "RPL1" not in top15

    qc = qc_mod.evaluate_qc_gates()
    assert qc["status"] == "PASS", json.dumps(qc, indent=2)
    assert qc["passed"] == 6


def test_qc_gate_hard_fails_when_positive_controls_corrupted(tmp_path: Path, monkeypatch) -> None:
    _seed_synthetic_workspace(tmp_path, monkeypatch, corrupt_controls=True)
    cohorts_mod.run_cohort_harmonization()
    targets_mod.score_targets()
    drugs_mod.score_drugs()
    qc = qc_mod.evaluate_qc_gates()
    assert qc["status"] == "FAIL"
    assert qc["passed"] < qc["total"]
