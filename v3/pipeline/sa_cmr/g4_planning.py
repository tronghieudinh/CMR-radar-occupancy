"""Baseline group G4 (planning) on the Cartesian 0.5 m grid, from stored RADIal or Boreas logits (validation resampling).

Purpose : compare threshold policies for path planning on one grid and one graph (design v3 section 3.2 group G4):
          cost_map_only (no mask), fixed_g0 (logit 0), global_H (reachability loss on the whole grid), corridor_K,
          corridor_KG (Theorem 4) and direct_ltt (Learn-then-Test on the planner's own collision loss), for the A*
          (8 neighbours) and lattice (forward) planners; planner outcomes Found and Coll are measured on the label grid.
Input   : run folders (validation logits/labels), RADIal labels.csv is not needed. Geometry: corridor K (x in [0, D_stop],
          |y| <= W, inside the field of view), start S (x <= 2 m, |y| <= 1 m), goal G (last 2 m of K): fixed by geometry,
          independent of scores and labels. Scores outside the field of view are -inf (free) and carry no obstacle.
Output  : rows (run, split, tier, alpha_c, method, planner): Pr{Found}, Pr{Coll}, Pr{Found and Coll}, Pr{Coll | Found}, P_FA,
          threshold index; summary with means and violation rates of Pr{Found and Coll} > alpha_c; CSV, never overwritten.
Run     : python g4_planning.py --runs RUN [RUN ...] --out DIR --splits 20 --jobs 18 [--dataset boreas --x0 0 --n_cal 6]
Boreas  : grid 128 x 224, 0-50 m, +-50 degrees, column 0 = left; recordings are drives (frame-id prefix); P_FA is computed on the whole grid.
Grid    : thresholds on a coarse logit grid (every 8th point of the fine grid, -8..8) plus -inf and +inf; the same coarse
          index is used for the planner and for P_FA. All planners are K-confined (the class covered by Theorem 4).
Note    : the planners find the cheapest path inside K; Coll = a path cell is an occupied cell of the label grid.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import baselines_g1_g2 as B
import corridor_tn5 as P4
import tn1_tn2_radial_val as T
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "plan"))
import sa_cmr_core as C  # noqa: E402

RES, X_MAX, Y_HALF = 0.5, 50.0, 25.0
D_STOP, HALF_W, START_X, START_Y, GOAL_DEPTH = 25.0, 6.0, 2.0, 1.0, 2.0
FINE = T.GRID
_c = np.flatnonzero((FINE[1:] >= -8.0) & (FINE[1:] <= 8.0)) + 1
COARSE_FINE_IDX = np.concatenate(([0], _c[::8]))                  # fine-grid indices of the coarse thresholds (index 0 = -inf)
CGRID = np.concatenate((FINE[COARSE_FINE_IDX], [np.inf]))         # coarse grid with the +inf sentinel as last entry
KC = len(CGRID)
PLANNERS = ("astar", "lattice")


DATASETS = {
    "radial": dict(rows=T.ROWS, cols=T.COLS, m_per_row=T.M_PER_ROW, deg_per_col=T.DEG_PER_COL, centre_col=T.COLS // 2, sign=T.SIGN),
    "boreas": dict(rows=128, cols=224, m_per_row=50.0 / 128, deg_per_col=100.0 / 224, centre_col=112, sign=-1),
}


def drive_of(fid):
    """Boreas frame id 'boreas-2021-04-08-12-44-000_<us>' -> drive 'boreas-2021-04-08-12-44'."""
    return "-".join(fid.split("_")[0].split("-")[:-1])


def drive_slices(ids):
    """(start, end) of each drive; raises if a drive is not one contiguous block."""
    out, seen, start = [], set(), 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or drive_of(ids[i]) != drive_of(ids[start]):
            k = drive_of(ids[start])
            if k in seen:
                raise ValueError(f"drive {k} is not contiguous")
            seen.add(k)
            out.append((start, i))
            start = i
    return out


def prep_boreas(run):
    """Per-frame fa_roi curve (share of free cells with score >= threshold, fine grid) and drive slices of a Boreas run."""
    lg = np.load(f"{run}/val_logits.npy", mmap_mode="r"); lb = np.load(f"{run}/val_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{run}/frame_ids_val.txt") if l.strip()]
    fa = np.full((len(ids), len(FINE)), np.nan)
    for i in range(len(ids)):
        free = np.sort(np.asarray(lg[i], np.float64)[np.asarray(lb[i]) == 0])
        if free.size:
            fa[i] = 1 - np.searchsorted(free, FINE, "left") / free.size
    return dict(ids=ids, cur={"fa_roi": fa}, slices=drive_slices(ids))


def make_geometry(rows=T.ROWS, cols=T.COLS, m_per_row=T.M_PER_ROW, deg_per_col=T.DEG_PER_COL, centre_col=T.COLS // 2, sign=T.SIGN):
    nx, ny = int(X_MAX / RES), int(2 * Y_HALF / RES)
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * RES, -Y_HALF + (np.arange(ny) + 0.5) * RES, indexing="ij")
    r, phi = np.hypot(X, Y), np.degrees(np.arctan2(Y, X))
    row = np.floor(r / m_per_row).astype(int)
    col = np.floor(centre_col + sign * phi / deg_per_col).astype(int)
    inside = (row < rows) & (col >= 0) & (col < cols)
    return dict(row=np.clip(row, 0, rows - 1), col=np.clip(col, 0, cols - 1), inside=inside, X=X, Y=Y)


def masks(geo, d_stop=D_STOP, half=HALF_W, x0=0.0):
    """Corridor K (x in [x0, d_stop], |y| <= half), start S (first 2 m of K, |y| <= 1), goal G (last 2 m of K); geometry only."""
    K = (geo["X"] >= x0) & (geo["X"] <= d_stop) & (np.abs(geo["Y"]) <= half) & geo["inside"]
    S = (geo["X"] <= x0 + START_X) & (np.abs(geo["Y"]) <= START_Y) & K
    G = (geo["X"] >= d_stop - GOAL_DEPTH) & K
    return K, S, G, geo["inside"].copy()


def project(polar, geo, fill):
    out = np.asarray(polar)[geo["row"], geo["col"]].astype(np.float64)
    out[~geo["inside"]] = fill
    return out


def first_crossing(f, n):
    """First index in [0, n) with f(i) true for a monotone predicate; n if never."""
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if f(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def plan_frames(run, part, idx, scene=(0.0, D_STOP, HALF_W), dataset="radial", planners=PLANNERS):
    """First crossing indices of the three reachability losses and found/collision flags for every threshold, for the frames `idx`
    of one stored part (logits and labels on the polar grid) and the given planners."""
    x0, d_stop, half = scene
    geo = make_geometry(**DATASETS[dataset])
    K, S, G, Kfull = masks(geo, d_stop, half, x0)
    lg = np.load(f"{run}/{part}_logits.npy", mmap_mode="r"); lb = np.load(f"{run}/{part}_labels.npy", mmap_mode="r")
    n = len(idx)
    kH, kK, kKG = (np.zeros((n, len(planners)), int) for _ in range(3))
    found, coll = (np.zeros((n, len(planners), KC), bool) for _ in range(2))
    for j, i in enumerate(idx):
        sc = project(np.asarray(lg[i], np.float64), geo, -np.inf)
        oc = project(np.asarray(lb[i], np.float64), geo, 0.0) > 0
        for pi, pl in enumerate(planners):
            loss = lambda g, which, KK, GG: C.corridor_reachability_loss(sc, oc.astype(np.uint8), KK, S, GG, g, res_m=RES, planner_type=pl)[which]
            kH[j, pi] = first_crossing(lambda k: loss(CGRID[k], 0, Kfull, G), KC)
            kK[j, pi] = first_crossing(lambda k: loss(CGRID[k], 0, K, G), KC)
            kKG[j, pi] = first_crossing(lambda k: loss(CGRID[k], 1, K, G), KC)
            for k in range(KC):
                path = P4.plan_path(sc, K, S, G, CGRID[k], pl)
                found[j, pi, k] = path is not None
                coll[j, pi, k] = path is not None and P4.collides(path, oc)
    return kH, kK, kKG, found, coll


def frame_job(args):
    run, lo, hi = args[:3]
    scene = tuple(args[3:6]) if len(args) > 3 else (0.0, D_STOP, HALF_W)
    return plan_frames(run, "val", range(lo, hi), scene, args[6] if len(args) > 6 else "radial")


def prep_g4(run, jobs, scene=(0.0, D_STOP, HALF_W), dataset="radial"):
    P = T.prep_run(run, {}) if dataset == "radial" else prep_boreas(run)
    N = len(P["ids"])
    edges = np.linspace(0, N, jobs + 1).astype(int)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        parts = list(ex.map(frame_job, [(run, int(a), int(b), *scene, dataset) for a, b in zip(edges[:-1], edges[1:]) if b > a]))
    for name, idx in zip(("kH", "kK", "kKG", "found", "coll"), range(5)):
        P[name] = np.concatenate([p[idx] for p in parts])
    return P


def step_curves(k_first, units):
    """Unit loss curves of a monotone 0/1 loss with first crossing index per frame: mean over the unit of 1{j >= k_i}."""
    j = np.arange(KC)
    return np.stack([(j[None, :] >= k_first[a:b, None]).mean(0) for a, b in units])


def to_fine_index(kc):
    return 0 if kc == 0 else COARSE_FINE_IDX[kc] if kc < KC - 1 else None


def select_rows(P, run, sp, units, fe, tier, alphas, delta=0.1, planners=PLANNERS):
    """Choose the threshold of every method from the unit curves of `units` (index ranges in the arrays of P) and measure the planning
    outcomes on the frames `fe`; P holds kH, kK, kKG, found, coll (per frame and planner) and cur['fa_roi'] (fine grid)."""
    k0 = int(np.argmin(np.abs(np.where(np.isfinite(CGRID), CGRID, 99) - 0.0)))
    fa = P["cur"]["fa_roi"]
    rows = []
    for al in alphas:
        for pi, pl in enumerate(planners):
            ks = {"cost_map_only": (KC - 1, True), "fixed_g0": (k0, True)}
            for name, key in (("global_H", "kH"), ("corridor_K", "kK"), ("corridor_KG", "kKG")):
                g = C.crc_select_threshold(step_curves(P[key][:, pi], units), np.arange(KC, dtype=float), al)
                ks[name] = (int(g) if np.isfinite(g) else 0, bool(np.isfinite(g)))
            cu = np.stack([P["coll"][a:b, pi].mean(0) for a, b in units])
            kd, okd = B.ltt_k(cu, al, delta)
            ks["direct_ltt"] = (kd, okd)
            for name, (k, ok) in ks.items():
                f, c = P["found"][fe, pi, k], P["coll"][fe, pi, k]
                fk = to_fine_index(k)
                pfa = float(np.nanmean(fa[fe, fk])) if fk is not None else 0.0
                rows.append(dict(run=run, split=sp, tier=tier, alpha_c=al, method=name, planner=pl, k=int(k), feasible=int(ok),
                                 n_units=len(units), pr_found=float(f.mean()), pr_coll=float(c.mean()), pr_found_and_coll=float((f & c).mean()),
                                 pr_coll_given_found=float((f & c).sum() / f.sum()) if f.any() else np.nan, pfa_roi=pfa))
    return rows


def cv_g4(P, run, n_splits, alphas, seed, n_cal=12, delta=0.1):
    if len(P["slices"]) <= n_cal:
        raise ValueError(f"{len(P['slices'])} recordings cannot give {n_cal} calibration and some evaluation recordings")
    rng = np.random.default_rng(seed)
    R = len(P["slices"]); rows = []
    for sp in range(n_splits):
        perm = rng.permutation(R)
        cal, ev = sorted(perm[:n_cal]), sorted(perm[n_cal:])
        sl_cal = [P["slices"][r] for r in cal]
        fe = np.concatenate([np.arange(a, b) for a, b in [P["slices"][r] for r in ev]])
        for tier in ("record", "frame"):
            units = T.make_units(sl_cal, "record") if tier == "record" else [(i, i + 1) for a, b in sl_cal for i in range(a, b)]
            rows += select_rows(P, run, sp, units, fe, tier, alphas[tier], delta)
    return rows


def summarise(rows):
    g = {}
    for r in rows:
        g.setdefault((r["run"], r["tier"], r["alpha_c"], r["method"], r["planner"]), []).append(r)
    out = []
    for (run, tier, al, m, pl), rs in g.items():
        d = dict(run=run, tier=tier, alpha_c=al, method=m, planner=pl, splits=len(rs), feasible_rate=float(np.mean([r["feasible"] for r in rs])))
        for k in ("pr_found", "pr_coll", "pr_found_and_coll", "pr_coll_given_found", "pfa_roi"):
            v = np.array([r[k] for r in rs], float)
            d[k] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        d["violation_found_and_coll"] = float(np.mean([r["pr_found_and_coll"] > al + 1e-12 for r in rs]))
        out.append(d)
    return out


def work(args):
    run, n_splits, alphas, seed, jobs, scene = args[:6]
    dataset, n_cal = (args[6], args[7]) if len(args) > 7 else ("radial", 12)
    t0 = time.time()
    P = prep_g4(run, jobs, scene, dataset)
    print(f"{run}: prepared in {time.time() - t0:.0f} s", flush=True)
    return cv_g4(P, run, n_splits, alphas, seed, n_cal=n_cal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--splits", type=int, default=20); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--alphas_record", nargs="+", type=float, default=[0.10, 0.20])
    ap.add_argument("--alphas_frame", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--x0", type=float, default=0.0, help="corridor start (m); RADIal labels are occupied up to about 6 m ahead")
    ap.add_argument("--d_stop", type=float, default=D_STOP); ap.add_argument("--half", type=float, default=HALF_W)
    ap.add_argument("--dataset", choices=list(DATASETS), default="radial"); ap.add_argument("--n_cal", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    rows = [r for run in a.runs for r in work((run, a.splits, {"record": a.alphas_record, "frame": a.alphas_frame}, a.seed, a.jobs, (a.x0, a.d_stop, a.half), a.dataset, a.n_cal))]
    T.write_csv(f"{a.out}/g4_rows_{ts}.csv", rows)
    T.write_csv(f"{a.out}/g4_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
