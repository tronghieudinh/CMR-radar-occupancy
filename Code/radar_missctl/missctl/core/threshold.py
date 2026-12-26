"""Constant-miss-rate threshold (Section IV of the paper).

    gamma_hat = max{ gamma : ( sum_i P_M^(i)(gamma) + 1 ) / (n + 1) <= alpha }          frame-level rule (3)
    gamma_hat_b = same with block averages of P_M over n_b blocks of consecutive frames  block-level rule (4)

Guarantee (conformal risk control): if the labelled frames (blocks) and a new frame (block) are exchangeable,
E[P_M(new)] <= alpha. Needs alpha >= 1/(n+1). LTT gives the high-probability version for frame events.

Reusable API
------------
    ctl = MissRateController(alpha=4e-3, rule="bin")        # "one" | "bin" | "clutter"
    ctl.fit(scores, labels, valid, logits=z, groups=None)   # groups: block id per frame -> block-level rule
    blocked = ctl.mask(new_scores, new_logits)
"""
import math

import numpy as np
from scipy import stats

from .detection import bin_loss, clutter_level, count_tables, range_bins


# --------------------------------------------------------------------------- candidate thresholds
def make_grid(occ_scores, n_levels=200, q_min=1e-6, q_max=0.5):
    """Candidate thresholds (ascending): -inf, then order statistics of the occupied scores at
    geometric miss levels. Order statistics make the grid equivariant under any increasing map of
    the score, so monotone calibrators give identical controlled masks."""
    occ = np.asarray(occ_scores, np.float64).ravel()
    if occ.size > 5_000_000:
        occ = occ[np.random.default_rng(0).choice(occ.size, 5_000_000, replace=False)]
    t = np.quantile(occ, np.geomspace(q_min, q_max, n_levels), method="lower") if occ.size else np.array([])
    return np.concatenate([[-np.inf], np.unique(t)])


# --------------------------------------------------------------------------- selection rules
def crc_from_risk(risk, alpha):
    """Largest index with risk <= alpha, given risk non-decreasing. Returns (index, feasible)."""
    bad = np.nonzero(risk > alpha + 1e-15)[0]
    if bad.size and bad[0] == 0:
        return 0, False
    return (int(bad[0]) - 1 if bad.size else len(risk) - 1), True


def crc_index(L, alpha, B=1.0):
    """Conformal risk control on per-frame losses L [n, G] in [0, B]."""
    return crc_from_risk((L.sum(0) + B) / (L.shape[0] + 1), alpha)


def block_means(L, groups):
    """[n_blocks, G] block averages of per-frame losses L [n, G]; groups = block id per frame."""
    groups = np.asarray(groups)
    return np.stack([L[groups == u].mean(0) for u in np.unique(groups)])


def block_crc_index(L, groups, alpha, B=1.0):
    """Block-level rule (4): conformal risk control with blocks as exchangeable units."""
    return crc_index(block_means(L, groups), alpha, B)


def hb_pvalue(rhat, n, alpha):
    """Hoeffding-Bentkus p-value of H0: risk > alpha, losses in [0, 1]."""
    if n <= 0:
        return 1.0
    a = min(rhat, alpha)

    def h1(x, m):
        x = min(max(x, 0.0), 1.0)
        return (0.0 if x <= 0 else x * math.log(x / m)) + (0.0 if x >= 1 else (1 - x) * math.log((1 - x) / (1 - m)))
    return min(math.exp(-n * h1(a, alpha)), math.e * float(stats.binom.cdf(math.ceil(n * rhat), n, alpha)), 1.0)


def hb_pvalues(rhat, n, alpha):
    """hb_pvalue for an array of observed risks (same formula, evaluated once for all candidates)."""
    rhat = np.asarray(rhat, np.float64)
    if n <= 0:
        return np.ones_like(rhat)
    x = np.clip(np.minimum(rhat, alpha), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(x <= 0, 0.0, x * np.log(np.where(x <= 0, 1.0, x) / alpha))
        t2 = np.where(x >= 1, 0.0, (1 - x) * np.log(np.where(x >= 1, 0.5, 1 - x) / (1 - alpha)))
    bentkus = np.e * stats.binom.cdf(np.ceil(n * rhat), n, alpha)
    return np.minimum(np.minimum(np.exp(-n * (t1 + t2)), bentkus), 1.0)


def ltt_index(L, alpha, delta):
    """Learn-then-Test with fixed-sequence testing from index 0 (most conservative):
    P(risk <= alpha) >= 1 - delta. Returns (index, feasible)."""
    p = hb_pvalues(L.mean(0), L.shape[0], alpha)
    fail = np.flatnonzero(p > delta)               # fixed sequence: stop at the first candidate that is not rejected
    last = int(fail[0]) - 1 if fail.size else len(p) - 1
    return max(last, 0), last >= 0


def random_halves(groups, rng, frac=0.5):
    """Calibration mask; whole groups (sequences) go to one side."""
    u = rng.permutation(np.unique(groups))
    k = max(1, min(len(u) - 1, int(round(frac * len(u)))))
    return np.isin(groups, u[:k])


# --------------------------------------------------------------------------- deployable controller
class MissRateController:
    """Constant-miss-rate threshold for one score map.

    rule  "one"     one threshold                        E[P_M] <= alpha
          "bin"     one threshold per range bin          E[P_M^b] <= alpha for every bin
          "clutter" one threshold per clutter level      E[P_M | level] <= alpha
    fit(..., groups=block_id_per_frame) uses the block-level rule (4) instead of the frame-level rule (3).
    The masks are invariant to any strictly increasing calibrator (Proposition 2), so the calibrator can be
    chosen for the cost map alone.
    """

    def __init__(self, alpha, rule="one", range_bin_edges=(0.0, 0.33, 0.66, 1.0), clutter_groups=3,
                 n_levels=200, B=1.0):
        assert rule in ("one", "bin", "clutter")
        self.alpha, self.rule, self.edges, self.K = float(alpha), rule, list(range_bin_edges), clutter_groups
        self.n_levels, self.B = n_levels, B
        self.gamma, self.feasible, self.clutter_edges, self.min_alpha, self.unit = None, None, None, None, "frame"

    def _select(self, L, groups):
        if groups is None:
            return crc_index(L, self.alpha, self.B)
        return block_crc_index(L, groups, self.alpha, self.B)

    def fit(self, scores, labels, valid=None, logits=None, clutter_edges=None, groups=None):
        valid = np.ones(labels.shape, bool) if valid is None else valid
        groups = None if groups is None else np.asarray(groups)
        self.unit = "frame" if groups is None else "block"
        H = scores.shape[1]
        bins = range_bins(H, self.edges)
        nb = len(self.edges) - 1
        grid = make_grid(scores[valid & (labels == 1)], self.n_levels)
        T = count_tables(scores, labels, valid, bins, nb, grid, reach=False)
        n_units = scores.shape[0] if groups is None else len(np.unique(groups))
        self.min_alpha = self.B / (n_units + 1)                       # smallest certifiable target
        if self.rule == "one":
            g, ok = self._select(T["MISS"].sum(1) / np.maximum(T["occ"].sum(1), 1)[:, None], groups)
            self.gamma, self.feasible = float(grid[g]), ok
        elif self.rule == "bin":
            res = [self._select(bin_loss(T, b), groups) for b in range(nb)]
            self.gamma, self.feasible = [float(grid[g]) for g, _ in res], all(ok for _, ok in res)
        else:
            if logits is None:
                raise ValueError("rule 'clutter' needs the logits of the labelled frames")
            if groups is not None:
                raise ValueError("rule 'clutter' is defined at frame level only")
            k = clutter_level(logits, valid)
            self.clutter_edges = (np.asarray(clutter_edges) if clutter_edges is not None
                                  else np.quantile(k, np.linspace(0, 1, self.K + 1)[1:-1]))
            grp = np.searchsorted(self.clutter_edges, k, "right")
            L = T["MISS"].sum(1) / np.maximum(T["occ"].sum(1), 1)[:, None]
            res = [crc_index(L[grp == j], self.alpha, self.B) if np.any(grp == j) else (0, False) for j in range(self.K)]
            self.min_alpha = self.B / (min(int(np.sum(grp == j)) for j in range(self.K)) + 1)
            self.gamma, self.feasible = [float(grid[g]) for g, _ in res], all(ok for _, ok in res)
        return self

    def mask(self, scores, logits=None, valid=None):
        """Boolean obstacle mask (True = blocked) for frames [n, H, W]."""
        if self.rule == "one":
            return scores >= self.gamma
        if self.rule == "bin":
            bins = range_bins(scores.shape[1], self.edges)
            return scores >= np.asarray(self.gamma)[bins][None, :, None]
        valid = np.ones(scores.shape, bool) if valid is None else valid
        grp = np.searchsorted(self.clutter_edges, clutter_level(logits, valid), "right")
        return scores >= np.asarray(self.gamma)[grp][:, None, None]

    def to_dict(self):
        return dict(alpha=self.alpha, rule=self.rule, unit=self.unit, gamma=self.gamma, feasible=self.feasible,
                    min_alpha=self.min_alpha, range_bin_edges=self.edges,
                    clutter_edges=None if self.clutter_edges is None else list(map(float, self.clutter_edges)))

    @classmethod
    def from_dict(cls, d):
        c = cls(d["alpha"], d["rule"], d["range_bin_edges"])
        c.gamma, c.feasible, c.min_alpha, c.unit = d["gamma"], d["feasible"], d["min_alpha"], d.get("unit", "frame")
        c.clutter_edges = None if d.get("clutter_edges") is None else np.asarray(d["clutter_edges"])
        return c
