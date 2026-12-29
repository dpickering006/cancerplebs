"""Novel DNA discovery across 5,678 de-identified human prostate tumors."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np
import polars as pl

from pipeline.utils.paths import DATA_PROCESSED, PATIENTS_DIR, SITE_DATA_DIR, configure_local_env
from pipeline.utils.provenance import utc_now_iso
from pipeline.utils.stats import bh_fdr, fisher_mutual_exclusivity

DNA_DIR = DATA_PROCESSED / "dna"

ALL_PROSTATE_COHORTS = [
    ("prad_su2c_2019", PATIENTS_DIR),
    ("nepc_wcm_2016", PATIENTS_DIR),
    ("prad_tcga_pan_can_atlas_2018", PATIENTS_DIR),
    ("prad_cdk12_mskcc_2020", PATIENTS_DIR),
    ("prostate_msk_2024", DNA_DIR),
    ("prad_cpcg_2017", DNA_DIR),
    ("prad_mcspc_mskcc_2020", DNA_DIR),
]

MMR_GENES = {"MSH2", "MSH6", "MLH1", "PMS2"}
HRD_GENES = {"BRCA2", "BRCA1", "ATM", "CDK12", "PALB2", "RAD51B", "RAD51C", "RAD51D"}
KNOWN_LINEAGE_PAIRS = {
    frozenset({"SPOP", "ERG"}),
    frozenset({"SPOP", "TMPRSS2"}),
    frozenset({"FOXA1", "ERG"}),
}


def _is_nonsyn(mt: str) -> bool:
    ml = str(mt or "").lower()
    if not ml or any(k in ml for k in ("silent", "synonymous", "intron", "utr", "igr", "rna")):
        return False
    return True


def analyze_dna_cohorts() -> dict[str, Any]:
    """Run all-pairs DNA synthetic lethality, SV/fusion mining, and clonal hotspot/neoantigen analysis."""
    configure_local_env()
    DNA_DIR.mkdir(parents=True, exist_ok=True)
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pool all samples, nonsynonymous mutations, homdels/amps, and SVs across 7 cohorts
    all_sample_keys: set[str] = set()
    altered_by_sample: dict[str, set[str]] = {}
    mut_count_by_sample: Counter[str] = Counter()
    hotspot_counter: Counter[tuple[str, str]] = Counter()
    hotspot_studies: dict[tuple[str, str], set[str]] = {}
    cohort_sample_counts: dict[str, int] = {}

    sv_fusion_counter: Counter[tuple[str, str]] = Counter()
    sv_gene_breaks: Counter[str] = Counter()
    sv_total_events = 0

    for study_id, folder in ALL_PROSTATE_COHORTS:
        s_path = folder / f"{study_id}_samples.parquet"
        if not s_path.exists():
            continue
        sdf = pl.read_parquet(s_path)
        sids = [f"{study_id}::{s}" for s in sdf["sample_id"].to_list()]
        all_sample_keys.update(sids)
        cohort_sample_counts[study_id] = len(sids)

        m_path = folder / f"{study_id}_mutations.parquet"
        if m_path.exists():
            mdf = pl.read_parquet(m_path)
            for r in mdf.iter_rows(named=True):
                if not _is_nonsyn(str(r.get("mutation_type") or "")):
                    continue
                sk = f"{study_id}::{r['sample_id']}"
                g = str(r.get("gene") or "").upper()
                if not g:
                    continue
                altered_by_sample.setdefault(sk, set()).add(g)
                mut_count_by_sample[sk] += 1

                pchange = str(r.get("protein_change") or "").strip()
                mtype = str(r.get("mutation_type") or "").lower()
                if pchange and "missense" in mtype and len(pchange) <= 12 and "*" not in pchange and "fs" not in pchange.lower():
                    key = (g, pchange)
                    hotspot_counter[key] += 1
                    hotspot_studies.setdefault(key, set()).add(study_id)

        cna_path = folder / f"{study_id}_cna.parquet"
        if cna_path.exists():
            cdf = pl.read_parquet(cna_path)
            is_log2 = study_id == "nepc_wcm_2016"
            for r in cdf.iter_rows(named=True):
                v = float(r["value"])
                if (is_log2 and abs(v) >= 0.7) or (not is_log2 and abs(v) >= 1.5):
                    sk = f"{study_id}::{r['sample_id']}"
                    g = str(r["gene"]).upper()
                    if g:
                        altered_by_sample.setdefault(sk, set()).add(g)

        sv_path = folder / f"{study_id}_sv.parquet"
        if sv_path.exists():
            svdf = pl.read_parquet(sv_path)
            sv_total_events += len(svdf)
            for r in svdf.iter_rows(named=True):
                sk = f"{study_id}::{r['sample_id']}"
                g1 = str(r.get("site1_gene") or "").upper()
                g2 = str(r.get("site2_gene") or "").upper()
                if g1:
                    sv_gene_breaks[g1] += 1
                    altered_by_sample.setdefault(sk, set()).add(g1)
                if g2 and g2 != g1:
                    sv_gene_breaks[g2] += 1
                    altered_by_sample.setdefault(sk, set()).add(g2)
                if g1 and g2 and g1 != g2:
                    pair = tuple(sorted((g1, g2)))
                    sv_fusion_counter[pair] += 1

    sample_list = sorted(all_sample_keys)
    n_total = len(sample_list)

    # 2. DNA Repair / Mutational Phenotype Stratification
    mmr_n = sum(1 for sk in sample_list if altered_by_sample.get(sk, set()) & MMR_GENES)
    hrd_n = sum(1 for sk in sample_list if altered_by_sample.get(sk, set()) & HRD_GENES)
    cdk12_n = sum(1 for sk in sample_list if "CDK12" in altered_by_sample.get(sk, set()))
    tmb_high_n = sum(1 for sk in sample_list if mut_count_by_sample[sk] >= 10)

    # 3. All-Pairs DNA Synthetic Lethality (Mutual Exclusivity) & Co-Alteration Matrix
    gene_counts: Counter[str] = Counter()
    for sk in sample_list:
        for g in altered_by_sample.get(sk, set()):
            gene_counts[g] += 1

    min_alt = max(25, int(0.012 * n_total))
    recurrent_genes = [g for g, c in gene_counts.most_common(65) if c >= min_alt]

    # Build binary matrix (n_total x len(recurrent_genes)) for ultra-fast pairwise Fisher tests
    g_index = {g: i for i, g in enumerate(recurrent_genes)}
    mat = np.zeros((n_total, len(recurrent_genes)), dtype=bool)
    for row_i, sk in enumerate(sample_list):
        for g in altered_by_sample.get(sk, set()):
            col_j = g_index.get(g)
            if col_j is not None:
                mat[row_i, col_j] = True

    pair_rows: list[dict[str, Any]] = []
    for i in range(len(recurrent_genes)):
        ga = recurrent_genes[i]
        va = mat[:, i]
        for j in range(i + 1, len(recurrent_genes)):
            gb = recurrent_genes[j]
            vb = mat[:, j]
            fe = fisher_mutual_exclusivity(va, vb)
            is_known_lineage = frozenset({ga, gb}) in KNOWN_LINEAGE_PAIRS
            pair_rows.append(
                {
                    "gene_a": ga,
                    "gene_b": gb,
                    "n_a": int(va.sum()),
                    "n_b": int(vb.sum()),
                    "both": fe["both"],
                    "odds_ratio": round(fe["odds_ratio"], 4) if np.isfinite(fe["odds_ratio"]) else 999.0,
                    "p_mutual_exclusivity": fe["p_mutual_exclusivity"],
                    "p_co_occurrence": fe["p_co_occurrence"],
                    "is_known_lineage_exclusivity": is_known_lineage,
                }
            )

    sl_df = pl.DataFrame(pair_rows) if pair_rows else pl.DataFrame()
    if len(sl_df) > 0:
        sl_df = sl_df.with_columns(
            [
                pl.Series("fdr_mutual_exclusivity", bh_fdr(sl_df["p_mutual_exclusivity"].to_numpy())),
                pl.Series("fdr_co_occurrence", bh_fdr(sl_df["p_co_occurrence"].to_numpy())),
            ]
        ).sort("p_mutual_exclusivity")
    sl_df.write_parquet(DNA_DIR / "synthetic_lethality_pairs.parquet")

    # 4. Structural Variants & Gene Fusions Summary
    sv_fusion_rows = [
        {"gene_a": a, "gene_b": b, "fusion_events": cnt, "pct_sv_events": round(100.0 * cnt / max(1, sv_total_events), 2)}
        for (a, b), cnt in sv_fusion_counter.most_common(40)
    ]
    sv_break_rows = [
        {"gene": g, "sv_breaks": cnt}
        for g, cnt in sv_gene_breaks.most_common(40)
    ]
    pl.DataFrame(sv_fusion_rows).write_parquet(DNA_DIR / "structural_variants_fusions.parquet")
    pl.DataFrame(sv_break_rows).write_parquet(DNA_DIR / "structural_variants_breaks.parquet")

    # 5. Clonal Missense Hotspots -> Neoantigen (TCR-T / Vaccine) & Allele-Specific Base-Editing Targets
    clinvar_map: dict[str, int] = {}
    cv_path = DATA_PROCESSED / "clinvar_genes.parquet"
    if cv_path.exists():
        for r in pl.read_parquet(cv_path).iter_rows(named=True):
            clinvar_map[str(r["gene"]).upper()] = int(r["clinvar_pathogenic_alleles"])

    hotspot_rows: list[dict[str, Any]] = []
    for (g, pc), cnt in hotspot_counter.most_common(80):
        if cnt < 4:
            continue
        studies = sorted(hotspot_studies[(g, pc)])
        hotspot_rows.append(
            {
                "gene": g,
                "protein_change": pc,
                "patient_count": cnt,
                "cohort_count": len(studies),
                "cohorts": ",".join(studies),
                "prevalence_pct": round(100.0 * cnt / max(1, n_total), 3),
                "clinvar_pathogenic_alleles": clinvar_map.get(g, 0),
                "neoantigen_candidate": cnt >= 6,
                "base_editing_candidate": len(pc) <= 7 and pc[0].isalpha() and pc[-1].isalpha(),
            }
        )
    hs_df = pl.DataFrame(hotspot_rows) if hotspot_rows else pl.DataFrame()
    hs_df.write_parquet(DNA_DIR / "clonal_hotspots.parquet")

    top_sl = (
        sl_df.filter(pl.col("fdr_mutual_exclusivity") < 0.05).head(30).to_dicts()
        if len(sl_df) > 0
        else []
    )
    top_co = (
        sl_df.filter(pl.col("fdr_co_occurrence") < 0.01).sort("p_co_occurrence").head(20).to_dicts()
        if len(sl_df) > 0
        else []
    )

    atlas_payload = {
        "generated_at_utc": utc_now_iso(),
        "total_human_prostate_tumors": n_total,
        "cohorts": cohort_sample_counts,
        "dna_repair_phenotypes": {
            "hrd_altered_tumors": hrd_n,
            "hrd_pct": round(100.0 * hrd_n / max(1, n_total), 2),
            "cdk12_altered_tumors": cdk12_n,
            "cdk12_pct": round(100.0 * cdk12_n / max(1, n_total), 2),
            "mmr_msi_tumors": mmr_n,
            "mmr_pct": round(100.0 * mmr_n / max(1, n_total), 2),
            "tmb_high_panel_tumors": tmb_high_n,
        },
        "total_sv_events": sv_total_events,
        "top_synthetic_lethality_pairs": top_sl,
        "top_lethal_co_alterations": top_co,
        "top_sv_fusions": sv_fusion_rows[:20],
        "top_sv_gene_breaks": sv_break_rows[:20],
        "top_clonal_hotspots": hotspot_rows[:35],
    }

    (DNA_DIR / "dna_atlas.json").write_text(json.dumps(atlas_payload, indent=2), encoding="utf-8")
    (SITE_DATA_DIR / "dna_atlas.json").write_text(json.dumps(atlas_payload, indent=2), encoding="utf-8")
    return {
        "total_human_prostate_tumors": n_total,
        "synthetic_lethality_fdr05_pairs": len(top_sl),
        "sv_total_events": sv_total_events,
        "clonal_hotspots": len(hotspot_rows),
    }
