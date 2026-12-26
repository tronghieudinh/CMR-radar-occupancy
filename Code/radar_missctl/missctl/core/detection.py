"""Cell-level detection quantities of a radar occupancy grid (Section III of the paper).

Per frame i and threshold gamma: P_M (miss probability, occupied cells with score < gamma) and P_FA (false-alarm
probability, free cells with score >= gamma), per range bin; clutter level kappa_i; reach level of every cell
(the smallest threshold at which the cell is connected to the near range through cells declared free).
Count tables hold these quantities for many thresholds at once, so that the threshold rules and the evaluation
protocols work on small integer arrays instead of the score maps.
"""
import numpy as np

EPS = 1e-7


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def range_bins(H, edges):
    """Range-bin index per row: rows [round(lo*H), round(hi*H)) belong to bin b."""
    out = np.zeros(H, np.int8)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        s = int(round(lo * H))
        e = min(H, max(s + 1, int(round(hi * H))))
        out[s:e] = b
    return out


# --------------------------------------------------------------------------- probability quality
def ece(p, y, n_bins=15):
    """Expected calibration error with equal-width bins; also returns (count, sum_p, sum_y) per bin."""
    p = np.asarray(p, np.float64)
    bins = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    cnt = np.bincount(bins, minlength=n_bins).astype(np.float64)
    sp = np.bincount(bins, weights=p, minlength=n_bins)
    sy = np.bincount(bins, weights=np.asarray(y, np.float64), minlength=n_bins)
    nz = cnt > 0
    return float(np.sum(np.abs(sp[nz] - sy[nz])) / max(cnt.sum(), 1)), (cnt, sp, sy)


def probability_metrics(p, y, valid, n_bins=15):
    pp = p[valid].astype(np.float64)
    yy = y[valid].astype(np.float64)
    return dict(brier=float(np.mean((pp - yy) ** 2)),
                nll=float(-np.mean(yy * np.log(pp + EPS) + (1 - yy) * np.log(1 - pp + EPS))),
                ece=ece(pp, yy, n_bins)[0])


def detection_metrics(blocked, y, valid, bins=None, n_bins=0):
    """P_M, P_FA, precision, F1 (pooled over all cells), plus per range bin."""
    occ = (y == 1) & valid
    free = (y == 0) & valid
    tp = float((occ & blocked).sum())
    fn = float((occ & ~blocked).sum())
    fp = float((free & blocked).sum())
    tn = float((free & ~blocked).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    out = dict(pm=fn / max(tp + fn, 1), pfa=fp / max(fp + tn, 1), precision=prec,
               f1=2 * prec * rec / max(prec + rec, 1e-12))
    if bins is not None:
        bmap = np.broadcast_to(bins[None, :, None], y.shape)
        for b in range(n_bins):
            ob, fb = occ & (bmap == b), free & (bmap == b)
            out[f"pm_bin{b}"] = float((ob & ~blocked).sum()) / max(float(ob.sum()), 1)
            out[f"pfa_bin{b}"] = float((fb & blocked).sum()) / max(float(fb.sum()), 1)
            out[f"free_share_bin{b}"] = float(fb.sum()) / max(float((valid & (bmap == b)).sum()), 1)
    return out


# --------------------------------------------------------------------------- exact thresholds from sorted scores
class SortedScores:
    """Exact P_M / P_FA at any threshold, from the sorted scores of occupied and free cells."""

    def __init__(self, s, y, valid):
        self.occ = np.sort(s[valid & (y == 1)].astype(np.float64))
        self.free = np.sort(s[valid & (y == 0)].astype(np.float64))

    def pm(self, t):
        return np.searchsorted(self.occ, t, side="left") / max(self.occ.size, 1)

    def pfa(self, t):
        return 1.0 - np.searchsorted(self.free, t, side="left") / max(self.free.size, 1)

    def threshold_for_pfa(self, target):
        """Smallest threshold whose P_FA does not exceed `target`."""
        k = int(np.floor(target * self.free.size))
        if k >= self.free.size:
            return -np.inf
        if k <= 0:
            return float(np.nextafter(self.free[-1], np.inf))
        return float(np.nextafter(self.free[self.free.size - k - 1], np.inf))


def bin_thresholds_for_pfa(score, y, valid, bins, n_bins, target, n_cand=3000):
    """One threshold per range bin minimising the misses subject to a total P_FA <= target
    (Lagrangian relaxation, exact on the candidate grid)."""
    bmap = np.broadcast_to(bins[None, :, None], y.shape)
    sb = [SortedScores(score, y, valid & (bmap == b)) for b in range(n_bins)]
    budget = target * sum(s.free.size for s in sb)
    cands = []
    for s in sb:
        allv = np.concatenate([s.occ, s.free])
        q = np.quantile(allv, np.linspace(0, 1, n_cand)) if allv.size else np.array([0.0])
        cands.append(np.unique(np.concatenate([q, [allv.min() - 1, allv.max() + 1]])) if allv.size else q)
    ff = [np.searchsorted(s.occ, c, "left") for s, c in zip(sb, cands)]
    fo = [s.free.size - np.searchsorted(s.free, c, "left") for s, c in zip(sb, cands)]

    def solve(lam):
        idx = [int(np.argmin(a + lam * b)) for a, b in zip(ff, fo)]
        return idx, sum(b[i] for b, i in zip(fo, idx))
    lo, hi = 0.0, 1e7
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if solve(mid)[1] > budget else (lo, mid)
    idx, _ = solve(hi)
    return np.array([c[i] for c, i in zip(cands, idx)])


# --------------------------------------------------------------------------- reach level and clutter
def reach_level(score, valid=None, seed_rows=1):
    """rho(u) = min over 8-connected paths from the first `seed_rows` range rows of the maximum
    score on the path. A cell is reported free AND connected to the near range at threshold
    gamma iff rho(u) < gamma (grey-level reconstruction by erosion)."""
    from skimage.morphology import reconstruction
    s = np.asarray(score, np.float64).copy()
    big = float(np.nanmax(s)) + 1.0 if s.size else 1.0
    if valid is not None:
        s[~valid] = big
    seed = np.full(s.shape, big + 1.0)
    seed[:seed_rows] = s[:seed_rows]
    return reconstruction(seed, s, method="erosion", footprint=np.ones((3, 3), bool))


def clutter_level(z, valid):
    """Label-free clutter level of each frame: mean binary entropy of sigmoid(z)."""
    p = np.clip(sigmoid(z.astype(np.float64)), 1e-6, 1 - 1e-6)
    h = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    v = valid.astype(np.float64)
    return (h * v).sum((1, 2)) / np.maximum(v.sum((1, 2)), 1)



# --------------------------------------------------------------------------- count tables
def count_tables(S, y, valid, bins, n_bins, thresholds, reach=True, seed_rows=1):
    """Per-frame counts at every threshold (cell declared occupied iff S >= t):
        occ[n,b], free[n,b]   occupied / free cells per range bin
        MISS[n,b,g]           occupied & S <  t
        FA[n,b,g]             free     & S >= t
        RMISS[n,g]            occupied & reach level < t   (missed AND connected to the near range)
        RFREE[n,g]            free     & reach level < t   (free space kept and reachable)"""
    N, G = S.shape[0], len(thresholds)
    T = dict(occ=np.zeros((N, n_bins), np.int32), free=np.zeros((N, n_bins), np.int32),
             MISS=np.zeros((N, n_bins, G), np.int32), FA=np.zeros((N, n_bins, G), np.int32))
    if reach:
        T["RMISS"] = np.zeros((N, G), np.int32)
        T["RFREE"] = np.zeros((N, G), np.int32)
    rows = [bins == b for b in range(n_bins)]
    for n in range(N):
        s, yy, vv = np.asarray(S[n], np.float64), y[n] == 1, valid[n]
        for b in range(n_bins):
            sb, yb, vb = s[rows[b]], yy[rows[b]], vv[rows[b]]
            so, sf = np.sort(sb[yb & vb]), np.sort(sb[~yb & vb])
            T["occ"][n, b], T["free"][n, b] = so.size, sf.size
            T["MISS"][n, b] = np.searchsorted(so, thresholds, "left")
            T["FA"][n, b] = sf.size - np.searchsorted(sf, thresholds, "left")
        if reach:
            rho = reach_level(s, vv, seed_rows)
            T["RMISS"][n] = np.searchsorted(np.sort(rho[yy & vv]), thresholds, "left")
            T["RFREE"][n] = np.searchsorted(np.sort(rho[~yy & vv]), thresholds, "left")
    return T


def subset(T, idx):
    return {k: v[idx] for k, v in T.items()}


def frame_loss(T, loss="pm", hole_cells=20):
    """[n, G] per-frame loss of one global threshold (non-decreasing along G)."""
    occ = np.maximum(T["occ"].sum(1), 1).astype(np.float64)[:, None]
    if loss == "pm":
        return T["MISS"].sum(1) / occ
    if loss == "reach_pm":
        return T["RMISS"] / occ
    if loss == "hole":
        return (T["RMISS"] > hole_cells).astype(np.float64)
    raise ValueError(loss)


def bin_loss(T, b):
    """[n, G] miss probability inside range bin b."""
    return T["MISS"][:, b, :] / np.maximum(T["occ"][:, b], 1).astype(np.float64)[:, None]


# --------------------------------------------------------------------------- evaluation on count tables
def evaluate(T, g_one=None, g_bin=None, g_frame=None, hole_cells=20):
    """Pooled metrics for one threshold index (g_one), one per range bin (g_bin [n_bins])
    or one per frame (g_frame [n])."""
    n, nb = T["occ"].shape
    if g_one is not None:
        gi = np.full((n, nb), int(g_one))
    elif g_bin is not None:
        gi = np.broadcast_to(np.asarray(g_bin, int)[None, :], (n, nb))
    else:
        gi = np.broadcast_to(np.asarray(g_frame, int)[:, None], (n, nb))
    r, c = np.arange(n)[:, None], np.arange(nb)[None, :]
    MISS, FA, occ, free = T["MISS"][r, c, gi], T["FA"][r, c, gi], T["occ"], T["free"]
    tp = occ.sum() - MISS.sum()
    prec, rec = tp / max(tp + FA.sum(), 1), tp / max(occ.sum(), 1)
    out = dict(pm=MISS.sum() / max(occ.sum(), 1), pm_frame=float(np.mean(MISS.sum(1) / np.maximum(occ.sum(1), 1))),
               pfa=FA.sum() / max(free.sum(), 1), f1=2 * prec * rec / max(prec + rec, 1e-12))
    for b in range(nb):
        out[f"pm_bin{b}"] = MISS[:, b].sum() / max(occ[:, b].sum(), 1)
        out[f"pfa_bin{b}"] = FA[:, b].sum() / max(free[:, b].sum(), 1)
    if "RMISS" in T and g_bin is None:
        g = gi[:, 0]
        RM, RF = T["RMISS"][np.arange(n), g], T["RFREE"][np.arange(n), g]
        out.update(reach_pm=RM.sum() / max(occ.sum(), 1), hole_rate=float(np.mean(RM > hole_cells)),
                   free_kept=RF.sum() / max(free.sum(), 1))
    return {k: float(v) for k, v in out.items()}
