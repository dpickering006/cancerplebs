"""Deterministic investigation for HYP-2026-0003: TP53 <-> CDK12 mutual exclusivity across 5,678 prostate tumors.

Tests:
1. Per-cohort 2x2 Fisher exact mutual exclusivity across all cohorts with >=5 CDK12 alterations.
2. Cochran-Mantel-Haenszel (CMH) cohort-stratified pooled OR & p-value.
3. TMB + cohort adjusted logistic regression (TP53 ~ CDK12 + log1p(TMB) + cohort).
4. Negative-control within-cohort permutation test verifying calibrated null.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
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
        tp53_set, cdk12_set = set(), set()
        tmb = {s: 0 for s in sids}

        mp = folder / f"{study_id}_mutations.parquet"
        if mp.exists():
            for r in pl.read_parquet(mp).iter_rows(named=True):
                if not _is_nonsyn(r.get("mutation_type")):
                    continue
                sid, g = r["sample_id"], str(r["gene"]).upper()
                if sid in tmb:
                    tmb[sid] += 1
                if g == "TP53":
                    tp53_set.add(sid)
                elif g == "CDK12":
                    cdk12_set.add(sid)

        cp = folder / f"{study_id}_cna.parquet"
        if cp.exists():
            is_log2 = study_id == "nepc_wcm_2016"
            for r in pl.read_parquet(cp).iter_rows(named=True):
                v = float(r["value"])
                g = str(r["gene"]).upper()
                if g == "TP53" and ((is_log2 and v <= -0.65) or (not is_log2 and v <= -1.5)):
                    tp53_set.add(r["sample_id"])
                elif g == "CDK12" and ((is_log2 and v <= -0.65) or (not is_log2 and v <= -1.5)):
                    cdk12_set.add(r["sample_id"])

        for sid in sids:
            rows.append({"study": study_id, "tp53": int(sid in tp53_set), "cdk12": int(sid in cdk12_set), "tmb": tmb[sid]})

    df = pl.DataFrame(rows)
    tables = []
    per_cohort = {}
    for st in sorted(df["study"].unique().to_list()):
        sub = df.filter(pl.col("study") == st)
        a = int(sub.filter((pl.col("cdk12") == 1) & (pl.col("tp53") == 1)).height)
        b = int(sub.filter((pl.col("cdk12") == 1) & (pl.col("tp53") == 0)).height)
        c = int(sub.filter((pl.col("cdk12") == 0) & (pl.col("tp53") == 1)).height)
        d = int(sub.filter((pl.col("cdk12") == 0) & (pl.col("tp53") == 0)).height)
        if (a + b) >= 5 and (a + c) >= 5:
            tables.append(np.array([[a, b], [c, d]], dtype=float))
            or_val, p_val = stats.fisher_exact([[a, b], [c, d]], alternative="less")
            per_cohort[st] = {"n": len(sub), "both": a, "cdk12_only": b, "tp53_only": c, "or": round(float(or_val), 3), "p_excl": float(p_val)}

    cmh = StratifiedTable(tables)
    cmh_or = float(cmh.oddsratio_pooled)
    cmh_p = float(cmh.test_null_odds().pvalue)

    pdf = df.to_pandas()
    X = sm.add_constant(
        pdf[["cdk12"]].assign(log_tmb=np.log1p(pdf["tmb"])).join(pd.get_dummies(pdf["study"], drop_first=True, dtype=float))
    )
    logit = sm.Logit(pdf["tp53"], X).fit(disp=False)
    beta = float(logit.params["cdk12"])
    logit_or = math.exp(beta)
    logit_p = float(logit.pvalues["cdk12"])

    rng = np.random.default_rng(202603)
    null_tables = []
    for st in sorted(df["study"].unique().to_list()):
        sub = df.filter(pl.col("study") == st)
        shuf = rng.permutation(sub["cdk12"].to_numpy())
        tp = sub["tp53"].to_numpy()
        a = int(np.sum((shuf == 1) & (tp == 1)))
        b = int(np.sum((shuf == 1) & (tp == 0)))
        c = int(np.sum((shuf == 0) & (tp == 1)))
        d = int(np.sum((shuf == 0) & (tp == 0)))
        if (a + b) >= 5 and (a + c) >= 5:
            null_tables.append(np.array([[a, b], [c, d]], dtype=float))
    null_p = float(StratifiedTable(null_tables).test_null_odds().pvalue)

    n_cdk12 = int(df["cdk12"].sum())
    n_wt = int(len(df) - n_cdk12)

    print(
        json.dumps(
            {
                "hypothesis_id": "HYP-2026-0003",
                "n_altered": n_cdk12,
                "n_control": n_wt,
                "effect_size": round(beta, 4),
                "p_value": float(logit_p),
                "fdr": float(min(1.0, logit_p * 7)),
                "cmh_pooled_or": round(cmh_or, 4),
                "cmh_p": float(cmh_p),
                "tmb_cohort_logit_or": round(logit_or, 4),
                "negative_control_null_p": round(null_p, 4),
                "negative_control_passed": bool(null_p > 0.05),
                "per_cohort": per_cohort,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
