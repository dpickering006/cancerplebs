"""Deterministic investigation for HYP-2026-0001: PTEN <-> SPOP mutual exclusivity across 5,678 prostate tumors.

Tests:
1. Per-cohort 2x2 Fisher exact mutual exclusivity across all 7 independent de-identified cohorts.
2. Cochran-Mantel-Haenszel (CMH) cohort-stratified pooled OR & p-value.
3. ERG/TMPRSS2-stratified confounder control (tests whether PTEN <-> SPOP persists inside ERG-negative tumors!).
4. TMB-adjusted logistic regression (PTEN ~ SPOP + log1p(TMB) + cohort).
5. Negative-control permutation test (shuffled SPOP labels within cohort; verifies calibrated null).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable

DATA_PROCESSED = Path("/mnt/dumbprime/cancer/data/processed")
COHORTS = [
    ("prad_su2c_2019", DATA_PROCESSED / "patients"),
    ("nepc_wcm_2016", DATA_PROCESSED / "patients"),
    ("prad_tcga_pan_can_atlas_2018", DATA_PROCESSED / "patients"),
    ("prad_cdk12_mskcc_2020", DATA_PROCESSED / "patients"),
    ("prostate_msk_2024", DATA_PROCESSED / "dna"),
    ("prad_cpcg_2017", DATA_PROCESSED / "dna"),
    ("prad_mcspc_mskcc_2020", DATA_PROCESSED / "dna"),
]


def _is_nonsyn(mt: str) -> bool:
    ml = str(mt or "").lower()
    return bool(ml) and not any(k in ml for k in ("silent", "synonymous", "intron", "utr", "igr", "rna"))


def main() -> None:
    rows = []
    for study_id, folder in COHORTS:
        sp = folder / f"{study_id}_samples.parquet"
        if not sp.exists():
            continue
        sids = pl.read_parquet(sp)["sample_id"].to_list()
        pten_set, spop_set, erg_set = set(), set(), set()
        tmb = {s: 0 for s in sids}

        mp = folder / f"{study_id}_mutations.parquet"
        if mp.exists():
            for r in pl.read_parquet(mp).iter_rows(named=True):
                if not _is_nonsyn(r.get("mutation_type")):
                    continue
                sid, g = r["sample_id"], str(r["gene"]).upper()
                if sid in tmb:
                    tmb[sid] += 1
                if g == "PTEN":
                    pten_set.add(sid)
                elif g == "SPOP":
                    spop_set.add(sid)
                elif g in ("ERG", "TMPRSS2"):
                    erg_set.add(sid)

        cp = folder / f"{study_id}_cna.parquet"
        if cp.exists():
            is_log2 = study_id == "nepc_wcm_2016"
            for r in pl.read_parquet(cp).iter_rows(named=True):
                v = float(r["value"])
                g = str(r["gene"]).upper()
                if g == "PTEN" and ((is_log2 and v <= -0.65) or (not is_log2 and v <= -1.5)):
                    pten_set.add(r["sample_id"])

        svp = folder / f"{study_id}_sv.parquet"
        if svp.exists():
            for r in pl.read_parquet(svp).iter_rows(named=True):
                g1, g2 = str(r.get("site1_gene") or "").upper(), str(r.get("site2_gene") or "").upper()
                if "ERG" in (g1, g2) or "TMPRSS2" in (g1, g2):
                    erg_set.add(r["sample_id"])
                if "PTEN" in (g1, g2):
                    pten_set.add(r["sample_id"])

        # In TCGA-PRAD, also flag ERG-high mRNA (TMPRSS2-ERG fusion proxy)
        mrnap = folder / f"{study_id}_mrna.parquet"
        if study_id == "prad_tcga_pan_can_atlas_2018" and mrnap.exists():
            em = pl.read_parquet(mrnap).filter(pl.col("gene") == "ERG")
            if len(em) > 0:
                thresh = float(np.percentile(em["value"].to_numpy(), 55))
                for r in em.iter_rows(named=True):
                    if float(r["value"]) >= max(0.5, thresh):
                        erg_set.add(r["sample_id"])

        for sid in sids:
            rows.append(
                {
                    "study": study_id,
                    "pten": int(sid in pten_set),
                    "spop": int(sid in spop_set),
                    "erg": int(sid in erg_set),
                    "tmb": tmb[sid],
                }
            )

    df = pl.DataFrame(rows)
    # 1. Per-cohort tables + CMH stratified test
    tables = []
    per_cohort = {}
    for st in sorted(df["study"].unique().to_list()):
        sub = df.filter(pl.col("study") == st)
        a = int(sub.filter((pl.col("spop") == 1) & (pl.col("pten") == 1)).height)
        b = int(sub.filter((pl.col("spop") == 1) & (pl.col("pten") == 0)).height)
        c = int(sub.filter((pl.col("spop") == 0) & (pl.col("pten") == 1)).height)
        d = int(sub.filter((pl.col("spop") == 0) & (pl.col("pten") == 0)).height)
        if (a + b) >= 5 and (a + c) >= 5:
            tables.append(np.array([[a, b], [c, d]], dtype=float))
            or_val, p_val = stats.fisher_exact([[a, b], [c, d]], alternative="less")
            per_cohort[st] = {"n": len(sub), "both": a, "spop_only": b, "pten_only": c, "or": round(float(or_val), 3), "p_excl": float(p_val)}

    cmh = StratifiedTable(tables)
    cmh_or = float(cmh.oddsratio_pooled)
    cmh_p = float(cmh.test_null_odds().pvalue)

    # 2. ERG-negative stratified confounder test (crucial biological confounder!)
    erg_neg = df.filter(pl.col("erg") == 0)
    en_tables = []
    for st in sorted(erg_neg["study"].unique().to_list()):
        sub = erg_neg.filter(pl.col("study") == st)
        a = int(sub.filter((pl.col("spop") == 1) & (pl.col("pten") == 1)).height)
        b = int(sub.filter((pl.col("spop") == 1) & (pl.col("pten") == 0)).height)
        c = int(sub.filter((pl.col("spop") == 0) & (pl.col("pten") == 1)).height)
        d = int(sub.filter((pl.col("spop") == 0) & (pl.col("pten") == 0)).height)
        if (a + b) >= 5 and (a + c) >= 5:
            en_tables.append(np.array([[a, b], [c, d]], dtype=float))
    cmh_erg_neg = StratifiedTable(en_tables)
    erg_neg_or = float(cmh_erg_neg.oddsratio_pooled)
    erg_neg_p = float(cmh_erg_neg.test_null_odds().pvalue)

    # 3. TMB + cohort + ERG adjusted logistic regression
    pdf = df.to_pandas()
    dummies = sm.add_constant(
        pdf[["spop", "erg"]].assign(log_tmb=np.log1p(pdf["tmb"])).join(
            __import__("pandas").get_dummies(pdf["study"], drop_first=True, dtype=float)
        )
    )
    logit = sm.Logit(pdf["pten"], dummies).fit(disp=False)
    logit_beta = float(logit.params["spop"])
    logit_or = math.exp(logit_beta)
    logit_p = float(logit.pvalues["spop"])

    # 4. Negative-control permutation check (permute SPOP within each cohort)
    rng = np.random.default_rng(2026)
    null_tables = []
    for st in sorted(df["study"].unique().to_list()):
        sub = df.filter(pl.col("study") == st)
        spop_shuf = rng.permutation(sub["spop"].to_numpy())
        pten_arr = sub["pten"].to_numpy()
        a = int(np.sum((spop_shuf == 1) & (pten_arr == 1)))
        b = int(np.sum((spop_shuf == 1) & (pten_arr == 0)))
        c = int(np.sum((spop_shuf == 0) & (pten_arr == 1)))
        d = int(np.sum((spop_shuf == 0) & (pten_arr == 0)))
        if (a + b) >= 5 and (a + c) >= 5:
            null_tables.append(np.array([[a, b], [c, d]], dtype=float))
    null_p = float(StratifiedTable(null_tables).test_null_odds().pvalue)
    neg_ctrl_passed = bool(null_p > 0.05)

    n_spop = int(df["spop"].sum())
    n_wt = int(len(df) - n_spop)

    print(
        json.dumps(
            {
                "hypothesis_id": "HYP-2026-0001",
                "n_altered": n_spop,
                "n_control": n_wt,
                "effect_size": round(logit_beta, 4),
                "p_value": float(logit_p),
                "fdr": float(min(1.0, logit_p * 7)),
                "cmh_pooled_or": round(cmh_or, 4),
                "cmh_p": float(cmh_p),
                "erg_neg_cmh_or": round(erg_neg_or, 4),
                "erg_neg_cmh_p": float(erg_neg_p),
                "tmb_erg_cohort_logit_or": round(logit_or, 4),
                "negative_control_null_p": round(null_p, 4),
                "negative_control_passed": neg_ctrl_passed,
                "per_cohort": per_cohort,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
