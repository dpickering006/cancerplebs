"""Deterministic statistical primitives for multi-omic oncology analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats
from statsmodels.stats.multitest import multipletests


def _clean(arr: list[float] | np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    return a[np.isfinite(a)]


def hedges_g(group_a: list[float] | np.ndarray, group_b: list[float] | np.ndarray) -> float:
    """Bias-corrected standardized mean difference (group_a - group_b)."""
    a = _clean(group_a)
    b = _clean(group_b)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    dof = na + nb - 2
    if dof <= 0:
        return float("nan")
    pooled_sd = math.sqrt(((na - 1) * va + (nb - 1) * vb) / dof)
    if pooled_sd == 0.0:
        return 0.0
    d = (float(np.mean(a)) - float(np.mean(b))) / pooled_sd
    # Small-sample Hedges J correction factor
    j = 1.0 - (3.0 / (4.0 * dof - 1.0)) if (4 * dof - 1) > 0 else 1.0
    return float(d * j)


def compare_two_groups(
    group_a: list[float] | np.ndarray, group_b: list[float] | np.ndarray
) -> dict[str, float | int]:
    """Compare group_a (altered) vs group_b (WT/reference) with exact N reporting."""
    a = _clean(group_a)
    b = _clean(group_b)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return {
            "n_a": na,
            "n_b": nb,
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "median_a": float("nan"),
            "median_b": float("nan"),
            "mean_diff": float("nan"),
            "hedges_g": float("nan"),
            "welch_p": float("nan"),
            "mwu_p": float("nan"),
        }

    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    med_a, med_b = float(np.median(a)), float(np.median(b))
    g = hedges_g(a, b)

    if na >= 2 and nb >= 2:
        try:
            _, welch_p = stats.ttest_ind(a, b, equal_var=False)
            welch_p = float(welch_p) if np.isfinite(welch_p) else 1.0
        except Exception:
            welch_p = 1.0
        try:
            _, mwu_p = stats.mannwhitneyu(a, b, alternative="two-sided")
            mwu_p = float(mwu_p) if np.isfinite(mwu_p) else 1.0
        except Exception:
            mwu_p = 1.0
    else:
        welch_p = float("nan")
        mwu_p = float("nan")

    return {
        "n_a": na,
        "n_b": nb,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "median_a": med_a,
        "median_b": med_b,
        "mean_diff": mean_a - mean_b,
        "hedges_g": g,
        "welch_p": welch_p,
        "mwu_p": mwu_p,
    }


def bh_fdr(pvalues: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving NaNs."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    mask = np.isfinite(p)
    if int(np.sum(mask)) == 0:
        return out
    _, q, _, _ = multipletests(np.clip(p[mask], 0.0, 1.0), method="fdr_bh")
    out[mask] = q
    return out


def fisher_mutual_exclusivity(
    a_present: list[bool] | np.ndarray, b_present: list[bool] | np.ndarray
) -> dict[str, float | int]:
    """2x2 Fisher exact test for mutual exclusivity (OR < 1) and co-occurrence."""
    a = np.asarray(a_present, dtype=bool)
    b = np.asarray(b_present, dtype=bool)
    both = int(np.sum(a & b))
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    neither = int(np.sum(~a & ~b))
    table = [[both, a_only], [b_only, neither]]
    odds_ratio, p_two = stats.fisher_exact(table, alternative="two-sided")
    _, p_excl = stats.fisher_exact(table, alternative="less")
    _, p_co = stats.fisher_exact(table, alternative="greater")
    return {
        "both": both,
        "a_only": a_only,
        "b_only": b_only,
        "neither": neither,
        "odds_ratio": float(odds_ratio) if np.isfinite(odds_ratio) else float("inf"),
        "p_two_sided": float(p_two),
        "p_mutual_exclusivity": float(p_excl),
        "p_co_occurrence": float(p_co),
    }


def survival_association(
    times: list[float] | np.ndarray,
    events: list[int] | np.ndarray,
    expression: list[float] | np.ndarray,
    *,
    include_km_curves: bool = False,
) -> dict[str, Any]:
    """Median-split log-rank test + univariate Cox PH hazard ratio."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    x = np.asarray(expression, dtype=float)
    mask = np.isfinite(t) & np.isfinite(x) & (t > 0)
    t, e, x = t[mask], e[mask], x[mask]
    n = len(t)
    n_events = int(np.sum(e == 1))
    if n < 12 or n_events < 4 or float(np.std(x)) == 0.0:
        return {
            "n": n,
            "n_events": n_events,
            "logrank_p": float("nan"),
            "cox_hr": float("nan"),
            "cox_p": float("nan"),
            "km_high": None,
            "km_low": None,
        }

    med = float(np.median(x))
    high = x >= med
    low = ~high
    if int(np.sum(high)) < 4 or int(np.sum(low)) < 4:
        return {
            "n": n,
            "n_events": n_events,
            "logrank_p": float("nan"),
            "cox_hr": float("nan"),
            "cox_p": float("nan"),
            "km_high": None,
            "km_low": None,
        }

    lr = logrank_test(t[high], t[low], event_observed_A=e[high], event_observed_B=e[low])
    logrank_p = float(lr.p_value) if np.isfinite(lr.p_value) else 1.0

    # Standardize expression for Cox HR per SD
    z = (x - float(np.mean(x))) / float(np.std(x))
    cox_hr = float("nan")
    cox_p = float("nan")
    try:
        import pandas as pd  # lifelines requires a tiny 3-col DataFrame

        df = pd.DataFrame({"T": t, "E": e, "X": z})
        cph = CoxPHFitter(penalizer=0.05)
        cph.fit(df, duration_col="T", event_col="E")
        cox_hr = float(cph.hazard_ratios_["X"])
        cox_p = float(cph.summary.loc["X", "p"])
    except Exception:
        pass

    km_high_data = None
    km_low_data = None
    if include_km_curves:
        kmf = KaplanMeierFitter()
        kmf.fit(t[high], event_observed=e[high])
        km_high_data = {
            "t": [round(float(v), 2) for v in kmf.survival_function_.index.tolist()],
            "s": [round(float(v), 4) for v in kmf.survival_function_.iloc[:, 0].tolist()],
            "n": int(np.sum(high)),
        }
        kmf.fit(t[low], event_observed=e[low])
        km_low_data = {
            "t": [round(float(v), 2) for v in kmf.survival_function_.index.tolist()],
            "s": [round(float(v), 4) for v in kmf.survival_function_.iloc[:, 0].tolist()],
            "n": int(np.sum(low)),
        }

    return {
        "n": n,
        "n_events": n_events,
        "logrank_p": logrank_p,
        "cox_hr": cox_hr,
        "cox_p": cox_p,
        "km_high": km_high_data,
        "km_low": km_low_data,
    }


def bootstrap_direction_stability(
    group_a: list[float] | np.ndarray,
    group_b: list[float] | np.ndarray,
    *,
    expect_negative: bool = True,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float | int]:
    """Deterministic bootstrap stability check for daily robustness spotlights."""
    a = _clean(group_a)
    b = _clean(group_b)
    if len(a) < 2 or len(b) < 2:
        return {"n_boot": 0, "direction_concordance": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = float(np.mean(sa) - np.mean(sb))
    concord = float(np.mean(diffs < 0.0) if expect_negative else np.mean(diffs > 0.0))
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_boot": n_boot,
        "direction_concordance": round(concord, 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
    }
