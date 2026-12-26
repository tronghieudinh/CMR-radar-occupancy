"""Polar range-azimuth grid and lidar free-space labels.

Grid convention (all datasets): row 0 = range 0, rows linear in range up to r_max; column 0 = azimuth -theta_max
(left), last column = +theta_max (right); azimuth = atan2(lateral to the right, forward).
Label convention: a cell is free (0) when the lidar sees the ground there before the first obstacle on its
azimuth; every other cell is 'occupied' (1), i.e., not observed free.
"""
import numpy as np


class Grid:
    def __init__(self, H, W, r_max, theta_max_deg):
        self.H, self.W, self.r_max, self.tmax = H, W, r_max, np.radians(theta_max_deg)
        self.r_edges = np.linspace(0.0, r_max, H + 1)

    def index(self, fwd, lat):
        """Row and column of points (fwd = forward, lat = to the right); -1 outside the grid."""
        r = np.hypot(fwd, lat)
        th = np.arctan2(lat, fwd)
        row = np.floor(r / self.r_max * self.H).astype(np.int64)
        col = np.floor((th / self.tmax + 1.0) / 2.0 * self.W).astype(np.int64)
        ok = (fwd > 0) & (row >= 0) & (row < self.H) & (col >= 0) & (col < self.W)
        return np.where(ok, row, -1), np.where(ok, col, -1), r


def fit_ground(p, iters=150, thr=0.15, seed=0):
    """RANSAC plane z = a x + b y + c on lidar points (radar frame). Returns height above the plane."""
    rng = np.random.default_rng(seed)
    sel = (p[:, 0] > 2) & (p[:, 0] < 40) & (np.abs(p[:, 1]) < 15)
    q = p[sel]
    if len(q) < 50:
        return p[:, 2] - np.percentile(p[:, 2], 5)
    zlow = np.percentile(q[:, 2], 40)
    q = q[q[:, 2] <= zlow + 0.5]
    best, best_n = None, -1
    for _ in range(iters):
        s = q[rng.choice(len(q), 3, replace=False)]
        A = np.c_[s[:, :2], np.ones(3)]
        try:
            coef = np.linalg.solve(A, s[:, 2])
        except np.linalg.LinAlgError:
            continue
        n = np.sum(np.abs(q[:, 0] * coef[0] + q[:, 1] * coef[1] + coef[2] - q[:, 2]) < thr)
        if n > best_n:
            best, best_n = coef, n
    inl = np.abs(q[:, 0] * best[0] + q[:, 1] * best[1] + best[2] - q[:, 2]) < thr
    A = np.c_[q[inl, :2], np.ones(inl.sum())]
    best = np.linalg.lstsq(A, q[inl, 2], rcond=None)[0]
    return p[:, 2] - (p[:, 0] * best[0] + p[:, 1] * best[1] + best[2])


def lidar_labels(pl, g, args):
    """Free-space labels from lidar points pl (radar frame): returns labels uint8 [H,W], observed bool [H,W]."""
    h = fit_ground(pl)
    row, col, r = g.index(pl[:, 0], -pl[:, 1])
    ok = row >= 0
    ground = ok & (h < args.ground_h)
    obst = ok & (h > args.obst_h_min) & (h < args.obst_h_max)
    # first obstacle range per azimuth column (needs >= min_pts points in the cell)
    occ = np.zeros((g.H, g.W), np.int32)
    np.add.at(occ, (row[obst], col[obst]), 1)
    occ_cell = occ >= args.min_pts
    first = np.full(g.W, g.H, np.int64)
    rows_any = np.where(occ_cell.any(0), occ_cell.argmax(0), g.H)
    first = np.minimum(first, rows_any)
    # farthest ground return per column (lidar coverage), smoothed over neighbouring columns
    gmax = np.full(g.W, -1, np.int64)
    np.maximum.at(gmax, col[ground], row[ground])
    k = args.smooth_cols
    gpad = np.pad(gmax, k, mode="edge")
    gmax = np.array([np.max(gpad[c:c + 2 * k + 1]) for c in range(g.W)])
    extent = np.minimum(first, gmax + 1)
    rr = np.arange(g.H)[:, None]
    free = rr < extent[None, :]
    observed = free | occ_cell
    return (~free).astype(np.uint8), observed
