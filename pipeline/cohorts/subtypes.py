"""Classify prostate cell lines and human tumor cohorts into 5 lethal molecular subtypes."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import polars as pl

from pipeline.utils.paths import (
    CELL_LINES_DIR,
    DATA_PROCESSED,
    PATIENTS_DIR,
    configure_local_env,
    load_yaml,
)
from pipeline.utils.stats import fisher_mutual_exclusivity

COHORTS_DIR = DATA_PROCESSED / "cohorts"

LOF_TOKENS = ("nonsense", "frame_shift", "frameshift", "splice", "stop_gained", "in_frame_del", "trunc")


def _norm_name(name: str) -> str:
    return "".join(ch for ch in str(name).upper() if ch.isalnum())


def _is_lof_mutation(mut_type: str) -> bool:
    ml = str(mut_type or "").lower()
    return any(tok in ml for tok in LOF_TOKENS)


def _is_nonsyn_mutation(mut_type: str) -> bool:
    ml = str(mut_type or "").lower()
    if not ml or "silent" in ml or "synonymous" in ml or "intron" in ml or "utr" in ml or "igr" in ml:
        return False
    return True


def classify_cell_lines() -> tuple[pl.DataFrame, dict[str, dict[str, Any]]]:
    """Classify Sanger prostate cell lines across all 5 subtypes & assign Evidence Mode."""
    subtypes_cfg = load_yaml("subtypes.yaml")
    min_n = int(subtypes_cfg.get("min_cell_lines_per_group", 2))

    models = pl.read_parquet(CELL_LINES_DIR / "prostate_models.parquet")
    muts_path = CELL_LINES_DIR / "prostate_mutations.parquet"
    crispr_path = CELL_LINES_DIR / "prostate_crispr_effect.parquet"
    gdsc_path = CELL_LINES_DIR / "prostate_gdsc.parquet"

    muts = pl.read_parquet(muts_path) if muts_path.exists() else pl.DataFrame()
    crispr = pl.read_parquet(crispr_path) if crispr_path.exists() else pl.DataFrame()
    gdsc = pl.read_parquet(gdsc_path) if gdsc_path.exists() else pl.DataFrame()

    # Identify which prostate models have CRISPR and GDSC coverage
    crispr_keys = set(crispr["model_key"].drop_nulls().to_list()) if len(crispr) > 0 else set()
    crispr_keys_norm = {_norm_name(k.split("_")[0]) for k in crispr_keys}
    gdsc_ids = set(gdsc["sanger_model_id"].drop_nulls().to_list()) if len(gdsc) > 0 else set()
    gdsc_names_norm = {_norm_name(n) for n in gdsc["cell_line_name"].drop_nulls().to_list()} if len(gdsc) > 0 else set()

    # Build per-model gene mutation sets
    mut_by_model: dict[str, set[str]] = {}
    lof_by_model: dict[str, set[str]] = {}
    if len(muts) > 0:
        cols_l = {c.lower(): c for c in muts.columns}
        m_col = cols_l.get("model_id", cols_l.get("sanger_model_id", muts.columns[0]))
        g_col = cols_l.get("gene_symbol", cols_l.get("symbol", muts.columns[1]))
        e_col = cols_l.get("effect", cols_l.get("mutation_type"))
        for row in muts.iter_rows(named=True):
            mid = str(row[m_col] or "").strip()
            g = str(row[g_col] or "").strip().upper()
            eff = str(row[e_col] or "") if e_col else "missense"
            if not mid or not g:
                continue
            if _is_nonsyn_mutation(eff):
                mut_by_model.setdefault(mid, set()).add(g)
            if _is_lof_mutation(eff):
                lof_by_model.setdefault(mid, set()).add(g)

    rows: list[dict[str, Any]] = []
    mode_summary: dict[str, dict[str, Any]] = {}

    for sub_slug, scfg in subtypes_cfg["subtypes"].items():
        known_alt = {_norm_name(x) for x in scfg.get("known_altered_cell_lines", [])}
        known_wt = {_norm_name(x) for x in scfg.get("known_wt_cell_lines", [])}
        drivers = [g.upper() for g in scfg.get("driver_genes", [])]
        rule = scfg.get("alteration_rule", "lof_or_homdel")

        crispr_alt_models: list[str] = []
        crispr_wt_models: list[str] = []
        gdsc_alt_models: list[str] = []
        gdsc_wt_models: list[str] = []

        for m in models.iter_rows(named=True):
            mid = str(m["model_id"])
            mname = str(m["model_name"])
            mnorm = _norm_name(mname)
            bid = str(m.get("broad_id") or "")

            has_crispr = (mid in crispr_keys) or (bid in crispr_keys) or (mnorm in crispr_keys_norm)
            has_gdsc = (mid in gdsc_ids) or (mnorm in gdsc_names_norm)

            model_muts = mut_by_model.get(mid, set())
            model_lofs = lof_by_model.get(mid, set())

            status = "unassigned"
            if mnorm in known_alt:
                status = "altered"
            elif mnorm in known_wt:
                status = "wt"
            elif rule == "lof_or_homdel":
                status = "altered" if any(d in model_lofs for d in drivers) else "wt"
            elif rule == "any_lof_or_homdel":
                status = "altered" if any(d in model_lofs for d in drivers) else "wt"
            elif rule == "rb1_tp53_or_nepc":
                status = "altered" if ("RB1" in model_muts and "TP53" in model_muts) else "wt"
            elif rule == "missense_or_lof":
                # SPOP: strictly require canonical mutation (0 in CCLE/DepMap prostate lines)
                status = "altered" if any(d in model_muts for d in drivers) else "wt"
            elif rule == "ar_lineage":
                status = "wt"

            rows.append(
                {
                    "subtype": sub_slug,
                    "model_id": mid,
                    "model_name": mname,
                    "broad_id": bid,
                    "status": status,
                    "has_crispr": has_crispr,
                    "has_gdsc": has_gdsc,
                }
            )
            if has_crispr:
                if status == "altered":
                    crispr_alt_models.append(mname)
                elif status == "wt":
                    crispr_wt_models.append(mname)
            if has_gdsc:
                if status == "altered":
                    gdsc_alt_models.append(mname)
                elif status == "wt":
                    gdsc_wt_models.append(mname)

        # Evidence Mode assignment: strictly prostate-only!
        # ar-lineage uses prostate vs non-prostate baseline + AR+ vs AR- prostate lines
        has_sufficient_lines = (
            (len(crispr_alt_models) >= min_n and len(crispr_wt_models) >= min_n)
            or (len(gdsc_alt_models) >= min_n and len(gdsc_wt_models) >= min_n)
            or (sub_slug == "ar-lineage" and (len(crispr_alt_models) + len(crispr_wt_models)) >= min_n)
        )
        evidence_mode = (
            "cell_line_and_patient" if has_sufficient_lines else "patient_driven_no_cell_line_model"
        )
        mode_summary[sub_slug] = {
            "evidence_mode": evidence_mode,
            "n_crispr_altered": len(crispr_alt_models),
            "n_crispr_wt": len(crispr_wt_models),
            "n_gdsc_altered": len(gdsc_alt_models),
            "n_gdsc_wt": len(gdsc_wt_models),
            "altered_lines": sorted(set(crispr_alt_models + gdsc_alt_models)),
            "wt_lines": sorted(set(crispr_wt_models + gdsc_wt_models)),
        }

    return pl.DataFrame(rows), mode_summary


def classify_patients() -> tuple[pl.DataFrame, dict[str, Any]]:
    """Classify human prostate tumors across SU2C-2019, NEPC-WCM-2016, TCGA-PRAD, and MSK-CDK12."""
    datasets_cfg = load_yaml("datasets.yaml")["cbioportal"]["studies"]
    subtypes_cfg = load_yaml("subtypes.yaml")["subtypes"]

    patient_rows: list[dict[str, Any]] = []
    study_counts: dict[str, dict[str, int]] = {}
    spop_erg_qc: dict[str, Any] = {}

    for study_id, scfg in datasets_cfg.items():
        samples_path = PATIENTS_DIR / f"{study_id}_samples.parquet"
        if not samples_path.exists():
            continue
        samples_df = pl.read_parquet(samples_path)
        sample_to_patient = dict(zip(samples_df["sample_id"].to_list(), samples_df["patient_id"].to_list()))
        all_samples = sorted(sample_to_patient.keys())

        muts_path = PATIENTS_DIR / f"{study_id}_mutations.parquet"
        cna_path = PATIENTS_DIR / f"{study_id}_cna.parquet"
        mrna_path = PATIENTS_DIR / f"{study_id}_mrna.parquet"
        clin_path = PATIENTS_DIR / f"{study_id}_clinical.parquet"

        muts = pl.read_parquet(muts_path) if muts_path.exists() else pl.DataFrame()
        cna = pl.read_parquet(cna_path) if cna_path.exists() else pl.DataFrame()
        mrna = pl.read_parquet(mrna_path) if mrna_path.exists() else pl.DataFrame()
        clin = pl.read_parquet(clin_path) if clin_path.exists() else pl.DataFrame()

        # Index per-sample driver alterations
        nonsyn_by_sample: dict[str, set[str]] = {}
        lof_by_sample: dict[str, set[str]] = {}
        if len(muts) > 0:
            for r in muts.iter_rows(named=True):
                sid = str(r["sample_id"])
                g = str(r["gene"]).upper()
                mt = str(r["mutation_type"])
                if _is_nonsyn_mutation(mt):
                    nonsyn_by_sample.setdefault(sid, set()).add(g)
                if _is_lof_mutation(mt):
                    lof_by_sample.setdefault(sid, set()).add(g)

        homdel_by_sample: dict[str, set[str]] = {}
        amp_by_sample: dict[str, set[str]] = {}
        is_log2 = "log2" in str(scfg.get("cna_profile") or "").lower()
        if len(cna) > 0:
            for r in cna.iter_rows(named=True):
                sid = str(r["sample_id"])
                g = str(r["gene"]).upper()
                v = float(r["value"])
                if (is_log2 and v <= -0.65) or (not is_log2 and v <= -1.5):
                    homdel_by_sample.setdefault(sid, set()).add(g)
                if (is_log2 and v >= 0.65) or (not is_log2 and v >= 1.5):
                    amp_by_sample.setdefault(sid, set()).add(g)

        # Clinical pathology & survival lookup
        nepc_samples: set[str] = set()
        crpc_adeno_samples: set[str] = set()
        os_months_by_pat: dict[str, float] = {}
        os_event_by_pat: dict[str, int] = {}
        os_m_attr = scfg.get("os_months_attr")
        os_s_attr = scfg.get("os_status_attr")
        if len(clin) > 0:
            for r in clin.iter_rows(named=True):
                attr = str(r["attr_id"]).upper()
                val = str(r["value"]).strip()
                val_l = val.lower()
                sid = str(r["sample_id"])
                pid = str(r["patient_id"])
                if sid and any(k in attr for k in ("HISTOLOGY", "DISEASE_CODE", "CLASSIFICATION", "TUMOR_TYPE", "PATHOLOGY", "SUBTYPE")):
                    if any(tok in val_l for tok in ("crpc-ne", "nepc", "neuroendocrine", "small cell")):
                        nepc_samples.add(sid)
                    elif any(tok in val_l for tok in ("crpc-adeno", "adeno")):
                        crpc_adeno_samples.add(sid)
                if os_m_attr and attr == os_m_attr.upper():
                    try:
                        os_months_by_pat[pid] = float(val)
                    except ValueError:
                        pass
                if os_s_attr and attr == os_s_attr.upper():
                    if val_l.startswith("1") or "deceased" in val_l or "progressed" in val_l or "recurred" in val_l:
                        os_event_by_pat[pid] = 1
                    elif val_l.startswith("0") or "living" in val_l or "progressionfree" in val_l or "diseasefree" in val_l or "censored" in val_l:
                        os_event_by_pat[pid] = 0

        # mRNA lookup for AR and ERG (for ar-lineage and SPOP/ERG mutual exclusivity QC!)
        ar_mrna: dict[str, float] = {}
        erg_mrna: dict[str, float] = {}
        if len(mrna) > 0:
            sub_m = mrna.filter(pl.col("gene").is_in(["AR", "ERG"]))
            for r in sub_m.iter_rows(named=True):
                if r["gene"] == "AR":
                    ar_mrna[str(r["sample_id"])] = float(r["value"])
                elif r["gene"] == "ERG":
                    erg_mrna[str(r["sample_id"])] = float(r["value"])

        # Compute SPOP vs ERG mutual exclusivity in TCGA-PRAD (famous biological positive control!)
        if study_id == "prad_tcga_pan_can_atlas_2018" and erg_mrna:
            erg_vals = np.asarray(list(erg_mrna.values()), dtype=float)
            erg_thresh = float(np.percentile(erg_vals, 55))
            spop_flags = []
            erg_flags = []
            for sid in all_samples:
                if sid not in erg_mrna:
                    continue
                is_spop = "SPOP" in nonsyn_by_sample.get(sid, set())
                is_erg_high = erg_mrna[sid] >= max(0.5, erg_thresh)
                spop_flags.append(is_spop)
                erg_flags.append(is_erg_high)
            if spop_flags:
                spop_erg_qc = {
                    "study_id": study_id,
                    "n_samples": len(spop_flags),
                    "n_spop": int(sum(spop_flags)),
                    "n_erg_high": int(sum(erg_flags)),
                    **fisher_mutual_exclusivity(spop_flags, erg_flags),
                }

        study_counts[study_id] = {"total_samples": len(all_samples)}
        for sub_slug in subtypes_cfg:
            n_alt = 0
            for sid in all_samples:
                pid = sample_to_patient[sid]
                ns = nonsyn_by_sample.get(sid, set())
                lf = lof_by_sample.get(sid, set())
                hd = homdel_by_sample.get(sid, set())
                am = amp_by_sample.get(sid, set())

                altered = False
                if sub_slug == "pten-deficient":
                    altered = ("PTEN" in lf) or ("PTEN" in hd) or ("PTEN" in ns)
                elif sub_slug == "rb1-tp53-nepc":
                    if study_id == "nepc_wcm_2016" and nepc_samples:
                        altered = sid in nepc_samples
                    else:
                        rb1_hit = ("RB1" in ns) or ("RB1" in hd)
                        tp53_hit = ("TP53" in ns) or ("TP53" in hd)
                        altered = (sid in nepc_samples) or (rb1_hit and tp53_hit)
                elif sub_slug == "hrd-dna-repair":
                    hrd_genes = {"BRCA2", "ATM", "CDK12", "BRCA1", "PALB2"}
                    altered = bool((lf | hd | ns) & hrd_genes)
                elif sub_slug == "ar-lineage":
                    if study_id == "nepc_wcm_2016" and crpc_adeno_samples:
                        altered = sid in crpc_adeno_samples
                    else:
                        altered = ("AR" in am) or ("AR" in ns) or ("FOXA1" in ns) or (ar_mrna.get(sid, -99.0) > 0.5)
                elif sub_slug == "spop-mutant":
                    altered = "SPOP" in ns

                if altered:
                    n_alt += 1
                patient_rows.append(
                    {
                        "study_id": study_id,
                        "subtype": sub_slug,
                        "sample_id": sid,
                        "patient_id": pid,
                        "status": "altered" if altered else "wt",
                        "os_months": os_months_by_pat.get(pid, float("nan")),
                        "os_event": os_event_by_pat.get(pid, -1),
                    }
                )
            study_counts[study_id][sub_slug] = n_alt

    return pl.DataFrame(patient_rows), {"studies": study_counts, "spop_erg_qc": spop_erg_qc}


def run_cohort_harmonization() -> dict[str, Any]:
    """Run cell-line & patient subtype classification and persist cohort metadata."""
    configure_local_env()
    COHORTS_DIR.mkdir(parents=True, exist_ok=True)

    cl_df, cl_summary = classify_cell_lines()
    cl_df.write_parquet(COHORTS_DIR / "cell_line_subtypes.parquet")

    pt_df, pt_summary = classify_patients()
    pt_df.write_parquet(COHORTS_DIR / "patient_subtypes.parquet")

    combined = {
        "cell_lines": cl_summary,
        "patients": pt_summary["studies"],
        "spop_erg_qc": pt_summary["spop_erg_qc"],
    }
    (COHORTS_DIR / "cohort_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined
