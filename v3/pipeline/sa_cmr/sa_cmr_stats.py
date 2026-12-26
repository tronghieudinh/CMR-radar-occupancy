"""Statistics of the SA-CMR experiments: two-level cluster bootstrap, paired permutation test, Holm by family.

Purpose : one tested place for the statistics used by every table (design v3, section 1 "Statistics").
Decision: the confidence interval is the PERCENTILE interval of a two-level cluster bootstrap (resample seeds,
          then units). The earlier text said "BCa"; a BCa correction for a two-level resample has no standard
          form, so the configuration now says "percentile". Interval ends are rounded OUTWARD.
Input   : arrays of per-unit values (units x seeds matrix for the bootstrap, two paired vectors for the test).
Output  : (mean, low, high); dict(mean_diff, d_z, p_value); Holm-adjusted p-values within each family.
Run     : imported; see tests/test_stats.py.
"""
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


def two_level_percentile_ci(matrix, alpha_ci=0.05, n_boot=2000, seed=2026, decimals=4) -> Tuple[float, float, float]:
    """matrix: (n_seeds, n_units). Resample seeds with replacement, then units with replacement; mean of the resample.
    Returns (mean, low, high) with the interval rounded outward to `decimals`."""
    M = np.asarray(matrix, dtype=np.float64)
    S, U = M.shape
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = M[np.ix_(rng.integers(0, S, S), rng.integers(0, U, U))].mean()
    lo, hi = np.quantile(means, [alpha_ci / 2, 1 - alpha_ci / 2])
    f = 10 ** decimals
    return float(M.mean()), math.floor(lo * f) / f, math.ceil(hi * f) / f


def paired_permutation(a, b, n_perm=10000, seed=2026) -> Dict[str, float]:
    """Two-sided paired sign-flip permutation test on per-unit differences; effect size d_z = mean/sd."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    obs = float(d.mean())
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    n = len(d)
    if n <= 12:      # exact enumeration of all 2^n sign patterns (e.g. ten Boreas drives: p_min = 2/1024)
        signs = np.array([[1.0 if (m >> i) & 1 else -1.0 for i in range(n)] for m in range(2 ** n)])
        p = float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(obs) - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        perm = (signs * d).mean(axis=1)
        p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
    return dict(mean_diff=obs, d_z=obs / sd if sd > 1e-12 else 0.0, p_value=p)


def holm(pvals: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def holm_by_family(rows: List[dict], family_keys: Sequence[str], p_key="p_value", out_key="p_holm") -> List[dict]:
    """Adds `out_key` to each row, applying Holm separately within each family (rows sharing family_keys)."""
    fam: Dict[tuple, List[int]] = {}
    for i, r in enumerate(rows):
        fam.setdefault(tuple(r[k] for k in family_keys), []).append(i)
    for idx in fam.values():
        adj = holm([rows[i][p_key] for i in idx])
        for i, a in zip(idx, adj):
            rows[i][out_key] = a
    return rows
