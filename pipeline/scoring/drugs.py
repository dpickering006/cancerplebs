"""Track B: Deterministic drug repurposing discovery (GDSC1/2 + ChEMBL + Open Targets)."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import polars as pl

from pipeline.utils.paths import (
    CELL_LINES_DIR,
    DATA_PROCESSED,
    SCORES_DIR,
    configure_local_env,
    load_yaml,
)
from pipeline.utils.stats import compare_two_groups

COHORTS_DIR = DATA_PROCESSED / "cohorts"


def _norm_name(s: str) -> str:
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


def _slugify(s: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")
    return slug or "compound"


def _clip01(x: float) -> float:
    if not np.isfinite(x):
        return 0.0
    return float(max(0.0, min(1.0, x)))


def _parse_targets(raw: str) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"[,;/|\s]+", str(raw).upper())
    return sorted({p.strip() for p in parts if len(p.strip()) >= 2 and p.strip() not in ("NA", "NONE", "OTHER", "UNKNOWN")})


def score_drugs() -> dict[str, Any]:
    """Run Track B drug repurposing across all 5 lethal prostate cancer subtypes."""
    configure_local_env()
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    subtypes_cfg = load_yaml("subtypes.yaml")["subtypes"]
    scoring_cfg = load_yaml("scoring.yaml")
    cohort_summary = json.loads((COHORTS_DIR / "cohort_summary.json").read_text(encoding="utf-8"))
    cl_subtypes = pl.read_parquet(COHORTS_DIR / "cell_line_subtypes.parquet")

    gdsc_df = pl.read_parquet(CELL_LINES_DIR / "prostate_gdsc.parquet")
    ot_drugs_df = pl.read_parquet(DATA_PROCESSED / "opentargets_drugs.parquet") if (DATA_PROCESSED / "opentargets_drugs.parquet").exists() else pl.DataFrame()
    chembl_df = pl.read_parquet(DATA_PROCESSED / "chembl_drug_targets.parquet") if (DATA_PROCESSED / "chembl_drug_targets.parquet").exists() else pl.DataFrame()

    # Build unified drug catalog: drug_name -> {targets, max_phase, prostate_ot_phase, moa, chembl_id, pathway}
    drug_catalog: dict[str, dict[str, Any]] = {}

    def _drug(name: str) -> dict[str, Any]:
        d = drug_catalog.get(name)
        if d is None:
            d = {
                "drug_name": name,
                "slug": _slugify(name),
                "targets": set(),
                "max_phase": 0,
                "prostate_ot_max_phase": 0,
                "is_approved": False,
                "chembl_id": "",
                "mechanism_of_action": "",
                "pathway_name": "",
                "in_gdsc": False,
            }
            drug_catalog[name] = d
        return d

    if len(chembl_df) > 0:
        for r in chembl_df.iter_rows(named=True):
            dn = str(r["drug_name"]).strip().upper()
            if not dn:
                continue
            d = _drug(dn)
            d["targets"].add(str(r["target_gene"]).strip().upper())
            d["max_phase"] = max(d["max_phase"], int(r.get("max_phase") or 0))
            if d["max_phase"] >= 4:
                d["is_approved"] = True
            if not d["chembl_id"]:
                d["chembl_id"] = str(r.get("molecule_chembl_id") or "")
            if not d["mechanism_of_action"]:
                d["mechanism_of_action"] = str(r.get("mechanism_of_action") or "")

    if len(ot_drugs_df) > 0:
        for r in ot_drugs_df.iter_rows(named=True):
            dn = str(r["drug_name"]).strip().upper()
            if not dn:
                continue
            d = _drug(dn)
            d["targets"].add(str(r["target_gene"]).strip().upper())
            d["max_phase"] = max(d["max_phase"], int(r.get("max_phase") or 0))
            d["prostate_ot_max_phase"] = max(d["prostate_ot_max_phase"], int(r.get("prostate_ot_max_phase") or 0))
            if r.get("is_approved"):
                d["is_approved"] = True
            if not d["chembl_id"]:
                d["chembl_id"] = str(r.get("chembl_id") or "")
            if not d["mechanism_of_action"]:
                d["mechanism_of_action"] = str(r.get("mechanism_of_action") or "")

    # Index GDSC records by drug_name
    gdsc_by_drug: dict[str, list[dict[str, Any]]] = {}
    if len(gdsc_df) > 0:
        for r in gdsc_df.iter_rows(named=True):
            dn = str(r["drug_name"]).strip().upper()
            if not dn:
                continue
            d = _drug(dn)
            d["in_gdsc"] = True
            for t in _parse_targets(str(r.get("putative_target") or "")):
                d["targets"].add(t)
            if not d["pathway_name"] and r.get("pathway_name"):
                d["pathway_name"] = str(r["pathway_name"])
            gdsc_by_drug.setdefault(dn, []).append(r)

    all_drug_dfs: list[pl.DataFrame] = []
    summary_out: dict[str, Any] = {}

    for sub_slug, scfg in subtypes_cfg.items():
        ev_mode = cohort_summary["cell_lines"][sub_slug]["evidence_mode"]
        weights = scoring_cfg["drug_weights"][ev_mode]
        pos_drugs = {x.upper() for x in scfg.get("positive_control_drugs", [])}
        soc_drugs = {x.upper() for x in scfg.get("standard_of_care_drugs", [])}

        # Load Track A target scores for this subtype
        t_df = pl.read_parquet(SCORES_DIR / f"targets_{sub_slug}.parquet")
        target_score_map: dict[str, float] = {}
        target_safety_map: dict[str, float] = {}
        for r in t_df.iter_rows(named=True):
            g = str(r["gene"]).upper()
            if not r["pan_essential_artifact"]:
                target_score_map[g] = float(r["composite_score"]) / 100.0
                target_safety_map[g] = float(r["safety_specificity_score"])

        # Subtype cell line status lookup
        sub_cl = cl_subtypes.filter(pl.col("subtype") == sub_slug)
        alt_keys: set[str] = set()
        wt_keys: set[str] = set()
        for r in sub_cl.iter_rows(named=True):
            ks = {str(r["model_id"]), _norm_name(r["model_name"])}
            if r["status"] == "altered":
                alt_keys.update(ks)
            elif r["status"] == "wt":
                wt_keys.update(ks)

        rows: list[dict[str, Any]] = []
        for dn, dinfo in drug_catalog.items():
            targets = sorted(dinfo["targets"])
            # For patient-driven mode, require clinical phase >= 2 or GDSC screening or positive control
            if ev_mode == "patient_driven_no_cell_line_model":
                if dinfo["max_phase"] < 2 and not dinfo["in_gdsc"] and dn not in pos_drugs:
                    continue

            # 1. GDSC prostate selectivity & baseline sensitivity
            g_recs = gdsc_by_drug.get(dn, [])
            alt_ic50: list[float] = []
            wt_ic50: list[float] = []
            alt_auc: list[float] = []
            wt_auc: list[float] = []
            all_z: list[float] = []
            for r in g_recs:
                sid = str(r.get("sanger_model_id") or "")
                cn = _norm_name(r.get("cell_line_name") or "")
                ic = float(r["ln_ic50"])
                auc = float(r["auc"])
                zs = float(r["z_score"])
                if np.isfinite(zs):
                    all_z.append(zs)
                if sid in alt_keys or cn in alt_keys:
                    if np.isfinite(ic):
                        alt_ic50.append(ic)
                    if np.isfinite(auc):
                        alt_auc.append(auc)
                elif sid in wt_keys or cn in wt_keys:
                    if np.isfinite(ic):
                        wt_ic50.append(ic)
                    if np.isfinite(auc):
                        wt_auc.append(auc)

            cmp_ic50 = compare_two_groups(alt_ic50, wt_ic50)
            mean_z = float(np.mean(all_z)) if all_z else float("nan")
            mean_auc_alt = float(np.mean(alt_auc)) if alt_auc else float("nan")
            mean_auc_wt = float(np.mean(wt_auc)) if wt_auc else float("nan")
            delta_auc = (mean_auc_alt - mean_auc_wt) if (np.isfinite(mean_auc_alt) and np.isfinite(mean_auc_wt)) else float("nan")

            # Lower LN_IC50 / AUC / Z_SCORE = stronger killing!
            s_diff_ic50 = _clip01((-cmp_ic50["mean_diff"]) / 2.5) if np.isfinite(cmp_ic50["mean_diff"]) else 0.0
            s_diff_auc = _clip01((-delta_auc) / 0.25) if np.isfinite(delta_auc) else 0.0
            s_z = _clip01((-mean_z) / 2.0) if np.isfinite(mean_z) else 0.0
            gdsc_selectivity = 0.45 * s_diff_ic50 + 0.35 * s_diff_auc + 0.20 * s_z

            # 2. Target grounding from Track A
            t_scores = [target_score_map[t] for t in targets if t in target_score_map]
            target_grounding = float(max(t_scores)) if t_scores else 0.0
            t_safeties = [target_safety_map[t] for t in targets if t in target_safety_map]
            target_safety = float(np.mean(t_safeties)) if t_safeties else 0.55

            # 3. Clinical maturity
            mp = int(dinfo["max_phase"])
            clinical_maturity = {4: 1.0, 3: 0.80, 2: 0.60, 1: 0.35}.get(mp, 0.15)

            # 4. Repurposing novelty & safety
            is_soc = dn in soc_drugs
            is_pos = dn in pos_drugs
            ot_p_phase = int(dinfo["prostate_ot_max_phase"])
            if is_soc:
                novelty_raw = 0.45
                trial_status = "Approved / SOC"
            elif ot_p_phase >= 4:
                novelty_raw = 0.50
                trial_status = "Approved in Prostate"
            elif ot_p_phase >= 3:
                novelty_raw = 0.65
                trial_status = "Active Phase III"
            elif ot_p_phase >= 1:
                novelty_raw = 0.78
                trial_status = f"Clinical Phase {ot_p_phase}"
            elif mp >= 4:
                novelty_raw = 1.00
                trial_status = "Untested Repurposing Opportunity (FDA Phase 4)"
            elif mp >= 2:
                novelty_raw = 0.88
                trial_status = f"Untested Repurposing Opportunity (Phase {mp})"
            else:
                novelty_raw = 0.40
                trial_status = "Preclinical / Tool Compound"

            novelty_safety = _clip01(0.65 * novelty_raw + 0.35 * target_safety)

            # Potency / baseline for PT-ONLY mode
            moa_l = dinfo["mechanism_of_action"].lower()
            inhib_bonus = 0.85 if any(k in moa_l for k in ("inhibitor", "antagonist", "blocker", "degrader")) else 0.55
            potency_baseline = _clip01(0.55 * inhib_bonus + 0.45 * (s_z if np.isfinite(mean_z) else 0.45))

            if ev_mode == "cell_line_and_patient":
                composite = 100.0 * (
                    weights["gdsc_selectivity"] * gdsc_selectivity
                    + weights["target_grounding"] * target_grounding
                    + weights["clinical_maturity"] * clinical_maturity
                    + weights["novelty_safety"] * novelty_safety
                )
            else:
                composite = 100.0 * (
                    weights["target_grounding"] * target_grounding
                    + weights["potency_and_gdsc_baseline"] * potency_baseline
                    + weights["clinical_maturity"] * clinical_maturity
                    + weights["novelty_safety"] * novelty_safety
                )

            # Skip compounds with zero evidence in this subtype unless positive control
            if composite < 12.0 and not is_pos:
                continue

            rows.append(
                {
                    "subtype": sub_slug,
                    "drug_name": dn,
                    "slug": dinfo["slug"],
                    "chembl_id": dinfo["chembl_id"],
                    "evidence_mode": ev_mode,
                    "composite_score": round(float(composite), 2),
                    "gdsc_selectivity_score": round(float(gdsc_selectivity), 4),
                    "target_grounding_score": round(float(target_grounding), 4),
                    "clinical_maturity_score": round(float(clinical_maturity), 4),
                    "novelty_safety_score": round(float(novelty_safety), 4),
                    "potency_baseline_score": round(float(potency_baseline), 4),
                    "max_phase": mp,
                    "prostate_ot_max_phase": ot_p_phase,
                    "is_approved": bool(dinfo["is_approved"]),
                    "is_soc": is_soc,
                    "is_positive_control": is_pos,
                    "trial_status": trial_status,
                    "targets": ",".join(targets[:8]),
                    "mechanism_of_action": dinfo["mechanism_of_action"] or dinfo["pathway_name"],
                    "in_gdsc": bool(dinfo["in_gdsc"]),
                    "gdsc_alt_n": int(cmp_ic50["n_a"]),
                    "gdsc_wt_n": int(cmp_ic50["n_b"]),
                    "gdsc_delta_ln_ic50": float(cmp_ic50["mean_diff"]),
                    "gdsc_delta_auc": float(delta_auc),
                    "gdsc_mean_z_score": float(mean_z),
                }
            )

        df = pl.DataFrame(rows).sort("composite_score", descending=True) if rows else pl.DataFrame()
        df.write_parquet(SCORES_DIR / f"drugs_{sub_slug}.parquet")
        if len(df) > 0:
            all_drug_dfs.append(df)
            summary_out[sub_slug] = {
                "evidence_mode": ev_mode,
                "drugs_scored": len(df),
                "top5": df.head(5).select(["drug_name", "composite_score", "max_phase", "is_positive_control"]).to_dicts(),
            }
        else:
            summary_out[sub_slug] = {"evidence_mode": ev_mode, "drugs_scored": 0, "top5": []}

    if all_drug_dfs:
        pl.concat(all_drug_dfs).write_parquet(SCORES_DIR / "all_drugs.parquet")
    return summary_out
