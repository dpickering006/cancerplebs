"""Deterministic, rule-based wet-lab validation checklist generator (zero LLM hallucination)."""

from __future__ import annotations


def generate_target_checklist(
    *,
    gene: str,
    subtype_slug: str,
    subtype_name: str,
    evidence_mode: str,
    altered_lines: list[str],
    wt_lines: list[str],
    vital_ihc_max: float | None,
    pan_essential_frac: float,
    positive_controls: list[str],
) -> list[str]:
    steps: list[str] = []
    if evidence_mode == "cell_line_and_patient" and altered_lines and wt_lines:
        alt_str = ", ".join(altered_lines[:4])
        wt_str = ", ".join(wt_lines[:4])
        steps.append(
            f"Cell-line panel ({subtype_name}): Test {gene} CRISPR/Cas9 KO (2 independent sgRNAs + non-targeting sgCtrl) or siRNA in altered prostate lines ({alt_str}) vs matched WT controls ({wt_str})."
        )
    else:
        steps.append(
            f"Model selection ({subtype_name} — Patient-Cohort Driven): Because <2 endogenous DepMap/Sanger prostate cell lines harbor this alteration, validate {gene} in CRISPR-engineered isogenic prostate lines (e.g., LNCaP/C4-2B with engineered driver) or patient-derived mCRPC organoids."
        )

    steps.append(
        f"Primary viability & specificity readouts: 96h CellTiter-Glo proliferation, 14-day clonogenic colony survival, and Annexin V / cleaved-PARP apoptosis assay confirming selective killing in {subtype_slug} context."
    )
    steps.append(
        f"Target engagement & pathway verification: Confirm {gene} protein depletion by Western blot at 48–72h and measure downstream lineage/signaling markers (AR/PSA, p-AKT S473, SYP/CHGA, or gamma-H2AX depending on subtype)."
    )

    if positive_controls:
        steps.append(f"Positive-control comparator: Include {', '.join(positive_controls[:3])} in parallel wells to benchmark effect magnitude.")

    if vital_ihc_max is not None and vital_ihc_max >= 0.6:
        steps.append(
            f"Safety watch-out: HPA shows medium/high normal-tissue expression (vital_ihc_max={vital_ihc_max:.2f}); include non-malignant prostate epithelial cells (RWPE-1 / BPH-1) and evaluate therapeutic window early."
        )
    else:
        steps.append(
            "Safety counter-screen: Include non-malignant prostate epithelial control (RWPE-1) to verify selectivity over normal epithelium."
        )

    if pan_essential_frac > 0.35:
        steps.append(
            f"Selectivity note: Non-prostate essentiality fraction is {pan_essential_frac:.2f}; titrate partial knockdown/degradation to separate cancer-selective vulnerability from general cytotoxicity."
        )

    return steps


def generate_drug_checklist(
    *,
    drug: str,
    targets: list[str],
    max_phase: int,
    trial_status: str,
    subtype_slug: str,
    subtype_name: str,
    evidence_mode: str,
    altered_lines: list[str],
    wt_lines: list[str],
    positive_controls: list[str],
) -> list[str]:
    steps: list[str] = []
    t_str = ", ".join(targets[:4]) if targets else "annotated mechanism"
    steps.append(
        f"Compound profile: {drug} (ChEMBL max clinical phase: {max_phase}; prostate trial status: {trial_status}; targets: {t_str})."
    )
    if evidence_mode == "cell_line_and_patient" and altered_lines and wt_lines:
        steps.append(
            f"Dose-response assay: Run 9-point half-log serial dilution (10 nM – 10 uM, DMSO <=0.1%) for 72–96h in altered ({', '.join(altered_lines[:4])}) vs WT ({', '.join(wt_lines[:4])}) prostate cell lines; compare IC50 and AUC."
        )
    else:
        steps.append(
            f"Organoid / isogenic screen ({subtype_name} — Patient-Cohort Driven): Test 9-point dose-response (10 nM – 10 uM) in patient-derived mCRPC organoids or isogenic CRISPR-engineered {subtype_slug} prostate models."
        )

    steps.append(
        f"On-target pharmacodynamics: Verify biochemical modulation of {t_str} at IC50 and 3x IC50 after 6h and 24h treatment, and test combination synergy (Bliss/Loewe) with standard-of-care enzalutamide or docetaxel."
    )
    if positive_controls:
        steps.append(f"Positive-control comparator: Run {', '.join(positive_controls[:2])} on the same plate to anchor potency and selectivity.")
    steps.append(
        "Counter-screen: Assess viability in non-malignant RWPE-1 cells to estimate in vitro selectivity index (SI = IC50_normal / IC50_tumor)."
    )
    return steps
