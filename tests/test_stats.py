"""Unit tests for deterministic statistical primitives."""

from __future__ import annotations

import math

import numpy as np

from pipeline.utils.stats import (
    bh_fdr,
    bootstrap_direction_stability,
    compare_two_groups,
    fisher_mutual_exclusivity,
    hedges_g,
    survival_association,
)


def test_hedges_g_and_compare_two_groups() -> None:
    altered = [-1.4, -1.2, -1.5, -1.3]
    wt = [-0.1, 0.0, -0.2, 0.1]
    g = hedges_g(altered, wt)
    assert g < -5.0

    res = compare_two_groups(altered, wt)
    assert res["n_a"] == 4
    assert res["n_b"] == 4
    assert res["mean_diff"] < -1.0
    assert res["welch_p"] < 0.001
    assert res["mwu_p"] < 0.05


def test_bh_fdr_preserves_nans() -> None:
    p = np.array([0.001, 0.01, np.nan, 0.5, 0.9])
    q = bh_fdr(p)
    assert math.isnan(q[2])
    assert q[0] <= q[1] <= q[3] <= q[4]
    assert q[0] < 0.01


def test_fisher_mutual_exclusivity_spop_erg_pattern() -> None:
    # 20 SPOP-only, 40 ERG-only, 0 both, 40 neither -> strong mutual exclusivity
    spop = [True] * 20 + [False] * 40 + [False] * 40
    erg = [False] * 20 + [True] * 40 + [False] * 40
    res = fisher_mutual_exclusivity(spop, erg)
    assert res["both"] == 0
    assert res["odds_ratio"] == 0.0
    assert res["p_mutual_exclusivity"] < 0.0001


def test_survival_association_high_risk_gene() -> None:
    rng = np.random.default_rng(7)
    n = 60
    expr = np.concatenate([rng.normal(2.0, 0.4, n // 2), rng.normal(-2.0, 0.4, n // 2)])
    times = np.concatenate([rng.uniform(5, 20, n // 2), rng.uniform(40, 90, n // 2)])
    events = np.concatenate([np.ones(n // 2, dtype=int), np.zeros(n // 2, dtype=int)])
    events[-5:] = 1
    res = survival_association(times, events, expr, include_km_curves=True)
    assert res["n"] == n
    assert res["logrank_p"] < 0.01
    assert res["cox_hr"] > 1.5
    assert res["km_high"] is not None
    assert res["km_low"] is not None


def test_bootstrap_direction_stability() -> None:
    res = bootstrap_direction_stability([-1.2, -1.0, -1.3], [0.1, 0.0, -0.1], expect_negative=True, n_boot=200)
    assert res["n_boot"] == 200
    assert res["direction_concordance"] >= 0.99
    assert res["ci_high"] < 0.0
