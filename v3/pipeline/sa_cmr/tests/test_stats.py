"""Known-answer tests for sa_cmr_stats.py (and the core versions it replaces in the tables)."""
import os
import sys

import numpy as np

import sa_cmr_stats as S
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "plan"))
import sa_cmr_core as C  # noqa: E402


def test_holm_known_values():
    assert np.allclose(S.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])      # textbook example
    assert np.allclose(S.holm([0.5]), [0.5]) and max(S.holm([0.9, 0.95, 0.99])) <= 1.0
    adj = S.holm([0.001, 0.002, 0.5])
    assert adj[0] <= adj[1] <= adj[2] and np.allclose(adj, [0.003, 0.004, 0.5])


def test_holm_by_family_is_separate_per_family():
    rows = [dict(t="A", p_value=0.01), dict(t="A", p_value=0.04), dict(t="B", p_value=0.01)]
    out = S.holm_by_family(rows, ["t"])
    assert np.allclose([r["p_holm"] for r in out], [0.02, 0.04, 0.01])


def test_permutation_identical_and_shifted():
    x = np.random.default_rng(0).normal(size=30)
    same = S.paired_permutation(x, x.copy(), n_perm=2000)
    assert same["p_value"] == 1.0 and same["mean_diff"] == 0 and same["d_z"] == 0
    shifted = S.paired_permutation(x + 2.0, x, n_perm=2000)
    assert shifted["p_value"] < 0.01 and shifted["mean_diff"] > 1.99
    assert abs(S.paired_permutation(x + 1, x, n_perm=500)["p_value"] - C.paired_unit_permutation_test(x + 1, x, n_perm=500)["p_value"]) < 1e-12  # agrees with the core


def test_bootstrap_ci_covers_mean_and_rounds_outward():
    rg = np.random.default_rng(1)
    M = rg.normal(0.3, 0.1, size=(5, 40))
    mean, lo, hi = S.two_level_percentile_ci(M, n_boot=1000, decimals=2)
    c = C.two_level_cluster_bootstrap_ci(M, n_boot=1000)
    assert lo <= c[1] and hi >= c[2] and lo < mean < hi                 # outward rounding of the core interval
    assert abs(lo * 100 - round(lo * 100)) < 1e-9 and abs(hi * 100 - round(hi * 100)) < 1e-9
    wide = S.two_level_percentile_ci(rg.normal(0, 1, size=(5, 5)), n_boot=500)
    narrow = S.two_level_percentile_ci(rg.normal(0, 1, size=(5, 200)), n_boot=500)
    assert (wide[2] - wide[1]) > (narrow[2] - narrow[1])                # more units -> narrower interval


def test_bootstrap_coverage_of_true_mean():
    rg = np.random.default_rng(2)
    hit = 0
    for k in range(120):
        M = rg.normal(0.5, 1.0, size=(3, 30))
        _, lo, hi = S.two_level_percentile_ci(M, n_boot=300, seed=k)
        hit += lo <= 0.5 <= hi
    assert hit / 120 > 0.85          # two-level percentile bootstrap under-covers slightly with few seeds; guard against gross errors


def test_exact_permutation_small_n_agrees_with_core():
    a = np.arange(10.0) + 5
    assert abs(S.paired_permutation(a, np.zeros(10))["p_value"] - 2 / 1024) < 1e-12
    x = np.random.default_rng(3).normal(size=9)
    assert abs(S.paired_permutation(x + 0.3, x)["p_value"] - C.paired_unit_permutation_test(x + 0.3, x)["p_value"]) < 1e-12
