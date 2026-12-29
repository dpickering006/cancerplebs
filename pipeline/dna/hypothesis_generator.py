"""Continual Hypothesis Ticket Generator & Cloud-Lab / CRO Assay Spec Builder."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from pipeline.utils.paths import DATA_PROCESSED, SITE_DATA_DIR, configure_local_env, load_yaml

DNA_DIR = DATA_PROCESSED / "dna"


def build_cloudlab_spec(
    *,
    hyp_id: str,
    title: str,
    subtype: str,
    category: str,
    gene_primary: str | None,
    drug_name: str | None,
    evidence_mode: str,
) -> dict[str, Any]:
    """Generate machine-readable assay spec compatible with Emerald Cloud Lab / Strateos / Science Exchange CROs."""
    is_drug = bool(drug_name)
    model_system = (
        "Isogenic CRISPR-engineered prostate cell lines (LNCaP/C4-2B) or patient-derived mCRPC organoids"
        if evidence_mode == "patient_driven_no_cell_line_model"
        else "Matched prostate cancer cell-line panel (LNCaP-Clone-FGC, PC-3, 22Rv1, DU-145, NCI-H660) + RWPE-1 non-malignant control"
    )
    return {
        "spec_version": "cancerplebs-cro-v1",
        "hypothesis_id": hyp_id,
        "compatible_providers": ["Emerald Cloud Lab (ECL)", "Strateos", "Science Exchange CRO Network", "Academic Wet-Lab"],
        "subtype": subtype,
        "category": category,
        "model_system": model_system,
        "perturbation": (
            {
                "type": "small_molecule_dose_response",
                "compound": drug_name,
                "concentration_points": 9,
                "range_uM": [0.01, 10.0],
                "vehicle": "DMSO <= 0.1%",
                "replicates": 3,
            }
            if is_drug
            else {
                "type": "crispr_cas9_knockout_or_sirna",
                "target_gene": gene_primary,
                "guides_per_gene": 2,
                "controls": ["non-targeting sgCtrl", "positive-control sgPLK1"],
                "replicates": 3,
            }
        ),
        "primary_readouts": [
            "CellTiter-Glo 72h/96h viability (IC50, AUC, Emax)",
            "14-day clonogenic colony survival",
            "On-target PD marker (Western blot / qPCR)",
            "RWPE-1 non-malignant selectivity index",
        ],
        "mandatory_qc_artifacts": [
            "STR cell-line authentication certificate",
            "Mycoplasma-negative test log",
            "Raw 96/384-well plate reader CSV (uploaded & SHA-256 hashed to R2)",
        ],
        "estimated_cro_cost_usd_band": "$2,500 - $6,500" if is_drug else "$4,500 - $11,000",
    }


def generate_hypothesis_queue() -> list[dict[str, Any]]:
    """Synthesize 110+ structured Hypothesis Tickets from v1 multi-omic dossiers + v2 5,678-tumor DNA discoveries."""
    configure_local_env()
    models_cfg = load_yaml("approved_models.yaml")["scoring_rules"]
    mults = models_cfg["subtype_multipliers"]
    year = dt.datetime.now(dt.UTC).year

    hypotheses: list[dict[str, Any]] = []
    seq = 1

    def _next_id() -> str:
        nonlocal seq
        hid = f"HYP-{year}-{seq:04d}"
        seq += 1
        return hid

    # 1. From v2 5,678-Tumor DNA Atlas (Synthetic Lethality, Structural Variants, Clonal Hotspots)
    dna_path = DNA_DIR / "dna_atlas.json"
    if dna_path.exists():
        dna = json.loads(dna_path.read_text(encoding="utf-8"))
        n_tumors = dna.get("total_human_prostate_tumors", 5678)

        for p in dna.get("top_synthetic_lethality_pairs", [])[:20]:
            if p.get("is_known_lineage_exclusivity"):
                continue
            ga, gb = p["gene_a"], p["gene_b"]
            hid = _next_id()
            sub = "spop-mutant" if "SPOP" in (ga, gb) else ("pten-deficient" if "PTEN" in (ga, gb) else "pan-prostate-dna")
            title = f"DNA Synthetic Lethality: {ga} <-> {gb} mutual exclusivity across {n_tumors:,} prostate tumors (OR={p['odds_ratio']})"
            hypotheses.append(
                {
                    "id": hid,
                    "title": title,
                    "subtype": sub,
                    "category": "dna_synthetic_lethality",
                    "gene_primary": ga,
                    "gene_partner": gb,
                    "drug_name": None,
                    "stage": 0,
                    "status": "OPEN",
                    "evidence_mode": "patient_driven_no_cell_line_model",
                    "bounty_multiplier": float(mults.get(sub, 1.5)),
                    "summary": (
                        f"Across {n_tumors:,} de-identified human prostate tumors, alterations in {ga} (n={p['n_a']}) and {gb} (n={p['n_b']}) "
                        f"co-occur in only {p['both']} tumors (OR={p['odds_ratio']}, Fisher p={p['p_mutual_exclusivity']:.2e}, FDR={p['fdr_mutual_exclusivity']:.2e}). "
                        f"Test whether this reflects true synthetic lethality vs cohort/lineage confounding."
                    ),
                    "falsification_criteria": (
                        f"Falsified if mutual exclusivity disappears (p > 0.05) after stratifying by cohort, TMB, and TMPRSS2-ERG/SPOP lineage, "
                        f"or if {gb} CRISPR knockout shows zero selective lethality in {ga}-altered models."
                    ),
                    "held_out_cohorts": ["prostate_msk_2024", "prad_cpcg_2017", "prad_mcspc_mskcc_2020"],
                    "seed_metrics": p,
                    "cloudlab_spec": build_cloudlab_spec(
                        hyp_id=hid, title=title, subtype=sub, category="dna_synthetic_lethality",
                        gene_primary=gb, drug_name=None, evidence_mode="patient_driven_no_cell_line_model",
                    ),
                }
            )

        for sv in dna.get("top_sv_fusions", [])[:10]:
            ga, gb = sv["gene_a"], sv["gene_b"]
            hid = _next_id()
            title = f"Structural Variant Vulnerability: {ga}-{gb} rearrangement ({sv['fusion_events']} SV events in MSK-2024/mCSPC)"
            hypotheses.append(
                {
                    "id": hid,
                    "title": title,
                    "subtype": "pan-prostate-dna",
                    "category": "dna_structural_variant",
                    "gene_primary": ga,
                    "gene_partner": gb,
                    "drug_name": None,
                    "stage": 0,
                    "status": "OPEN",
                    "evidence_mode": "patient_driven_no_cell_line_model",
                    "bounty_multiplier": 1.5,
                    "summary": (
                        f"Recurrent DNA structural rearrangement linking {ga} and {gb} observed {sv['fusion_events']} times "
                        f"({sv['pct_sv_events']}% of prostate SV events). Identify fusion-specific transcriptional dependencies or druggable co-alterations."
                    ),
                    "falsification_criteria": "Falsified if fusion-positive tumors show no reproducible differential pathway vulnerability or clinical outcome difference vs fusion-negative tumors.",
                    "held_out_cohorts": ["prostate_msk_2024", "prad_mcspc_mskcc_2020", "prad_su2c_2019"],
                    "seed_metrics": sv,
                    "cloudlab_spec": build_cloudlab_spec(
                        hyp_id=hid, title=title, subtype="pan-prostate-dna", category="dna_structural_variant",
                        gene_primary=ga, drug_name=None, evidence_mode="patient_driven_no_cell_line_model",
                    ),
                }
            )

        for hs in dna.get("top_clonal_hotspots", [])[:15]:
            g, pc = hs["gene"], hs["protein_change"]
            hid = _next_id()
            sub = "spop-mutant" if g == "SPOP" else ("ar-lineage" if g in ("AR", "FOXA1") else "pan-prostate-dna")
            title = f"Clonal DNA Hotspot Neoantigen / Base-Editing Target: {g} p.{pc} ({hs['patient_count']} patients across {hs['cohort_count']} cohorts)"
            hypotheses.append(
                {
                    "id": hid,
                    "title": title,
                    "subtype": sub,
                    "category": "dna_hotspot_neoantigen",
                    "gene_primary": g,
                    "gene_partner": None,
                    "drug_name": None,
                    "stage": 0,
                    "status": "OPEN",
                    "evidence_mode": "patient_driven_no_cell_line_model",
                    "bounty_multiplier": float(mults.get(sub, 1.5)),
                    "summary": (
                        f"Recurrent tumor-specific somatic missense hotspot {g} p.{pc} detected in {hs['patient_count']} prostate tumors "
                        f"({hs['prevalence_pct']}% prevalence across {hs['cohorts']}). Evaluate MHC-I/II neoantigen presentation (common HLA-A*02:01 / A*03:01 alleles) "
                        f"and allele-specific CRISPR/base-editing tractability."
                    ),
                    "falsification_criteria": "Falsified if mutant peptide shows weak predicted HLA binding (IC50 > 500 nM across common alleles) AND poor PAM/base-editor window accessibility.",
                    "held_out_cohorts": ["prostate_msk_2024", "prad_cpcg_2017", "prad_su2c_2019"],
                    "seed_metrics": hs,
                    "cloudlab_spec": build_cloudlab_spec(
                        hyp_id=hid, title=title, subtype=sub, category="dna_hotspot_neoantigen",
                        gene_primary=g, drug_name=None, evidence_mode="patient_driven_no_cell_line_model",
                    ),
                }
            )

    # 2. From v1 Multi-Omic Target Dossiers (Top 8 novel targets per subtype = 40 hypotheses)
    td_path = SITE_DATA_DIR / "target_dossiers.json"
    if td_path.exists():
        td = json.loads(td_path.read_text(encoding="utf-8"))
        by_sub: dict[str, list[dict[str, Any]]] = {}
        for item in td:
            if not item.get("is_positive_control"):
                by_sub.setdefault(item["subtype"], []).append(item)
        for sub, items in by_sub.items():
            for item in items[:8]:
                g = item["gene"]
                hid = _next_id()
                title = f"Novel Target Replication: {g} in {item['subtype_name']} (v1 score {item['composite_score']}/100)"
                hypotheses.append(
                    {
                        "id": hid,
                        "title": title,
                        "subtype": sub,
                        "category": "target_dependency",
                        "gene_primary": g,
                        "gene_partner": None,
                        "drug_name": None,
                        "stage": 0,
                        "status": "OPEN",
                        "evidence_mode": item["evidence_mode"],
                        "bounty_multiplier": float(mults.get(sub, 1.0)),
                        "summary": (
                            f"Prioritized novel target {g} in {item['subtype_name']} (composite={item['composite_score']}, "
                            f"pan_essential_frac={item['stats'].get('pan_essential_frac')}, active_trials={item.get('trials_active', 0)}). "
                            f"Independently replicate dependency, test confounders (copy-number amplification artifact, normal-tissue toxicity), and propose mechanistic biomarker."
                        ),
                        "falsification_criteria": (
                            f"Falsified if {g} dependency is driven by copy-number cutting artifact, fails orthogonal survival/expression validation in held-out cohorts, "
                            f"or exhibits unacceptable vital-organ toxicity."
                        ),
                        "held_out_cohorts": ["prostate_msk_2024", "prad_mcspc_mskcc_2020", "prad_su2c_2019"],
                        "seed_metrics": item["stats"],
                        "cloudlab_spec": build_cloudlab_spec(
                            hyp_id=hid, title=title, subtype=sub, category="target_dependency",
                            gene_primary=g, drug_name=None, evidence_mode=item["evidence_mode"],
                        ),
                    }
                )

    # 3. From v1 Drug Repurposing Dossiers (Top 8 novel FDA/Phase 2-4 repurposing drugs per subtype = 40 hypotheses)
    dd_path = SITE_DATA_DIR / "drug_dossiers.json"
    if dd_path.exists():
        dd = json.loads(dd_path.read_text(encoding="utf-8"))
        by_sub_d: dict[str, list[dict[str, Any]]] = {}
        for item in dd:
            if not item.get("is_positive_control"):
                by_sub_d.setdefault(item["subtype"], []).append(item)
        for sub, items in by_sub_d.items():
            for item in items[:8]:
                drug = item["drug"]
                tgts = item.get("targets") or []
                hid = _next_id()
                title = f"Drug Repurposing: {drug} (Phase {item.get('max_phase', '?')}) in {item['subtype_name']} (score {item['composite_score']}/100)"
                hypotheses.append(
                    {
                        "id": hid,
                        "title": title,
                        "subtype": sub,
                        "category": "drug_repurposing",
                        "gene_primary": tgts[0] if tgts else None,
                        "gene_partner": None,
                        "drug_name": drug,
                        "stage": 0,
                        "status": "OPEN",
                        "evidence_mode": item["evidence_mode"],
                        "bounty_multiplier": float(mults.get(sub, 1.0)),
                        "summary": (
                            f"Clinical-stage/FDA compound {drug} (max_phase={item.get('max_phase')}, status='{item.get('trial_status')}', targets={', '.join(tgts[:4])}) "
                            f"scored {item['composite_score']}/100 in {item['subtype_name']}. Evaluate achievable human Cmax vs prostate IC50, target expression in mCRPC, and prior clinical failure reasons."
                        ),
                        "falsification_criteria": (
                            f"Falsified if clinically achievable free plasma Cmax of {drug} is >10x below prostate IC50, "
                            f"or if prior Phase II/III mCRPC trials already failed for lack of efficacy in this biomarker subgroup."
                        ),
                        "held_out_cohorts": ["prostate_msk_2024", "prad_su2c_2019", "nepc_wcm_2016"],
                        "seed_metrics": {**item.get("stats", {}), "max_phase": item.get("max_phase"), "targets": tgts},
                        "cloudlab_spec": build_cloudlab_spec(
                            hyp_id=hid, title=title, subtype=sub, category="drug_repurposing",
                            gene_primary=tgts[0] if tgts else None, drug_name=drug, evidence_mode=item["evidence_mode"],
                        ),
                    }
                )

    (DNA_DIR / "seeded_hypotheses.json").write_text(json.dumps(hypotheses, indent=2), encoding="utf-8")
    (SITE_DATA_DIR / "hypotheses_seed.json").write_text(json.dumps(hypotheses, indent=2), encoding="utf-8")
    return hypotheses
