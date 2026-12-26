"""Clearance and swept-cell check of the corridor guarantee on RADIal (addendum B24).

Purpose : two limits of the corridor result are measured instead of only stated. (A) Collision is checked on the cells of the path;
          here the path also counts as colliding if a cell crossed by the segment between two consecutive path cells is occupied
          (closed squares, so a diagonal step through a corner touches both corner cells). The thresholds are the registered ones, so
          the share of found paths that collide on a segment but not on a cell is measured. (B) The loss is recalibrated for a
          clearance d_min > 0 (the path counts as colliding if a path cell is within d_min metres of an occupied cell): the first
          crossing index of H_{K,T}(.; d_min) is computed on every validation frame, the CRC threshold is chosen on the validation
          recordings at alpha_c, and found, collision and P_FA are measured on the test frames.
Input   : --runs RADIal run folders (val and test logits and labels), --registered_rows (g4 rows of the registered run),
          --lattice_rows (rows of the lattice run), --out prefix; options --d_min, --jobs, --stride (tests only).
Output  : `<prefix>_swept.csv` (part A, one row per network, planner, method), `<prefix>_clearance.csv` (part B, one row per network
          and d_min) and `<prefix>_identity.txt` (checks against the registered rows). Existing files are never overwritten.
Cost    : CPU only; the first crossing needs about log2(K) reachability computations per frame and clearance.
Run     : nice python clearance_swept_check.py --runs R... --registered_rows G --lattice_rows L --out prefix --jobs 8
"""
import argparse
import csv
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sa_cmr"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "plan"))
import corridor_tn5 as P4  # noqa: E402
import g4_planning as G4  # noqa: E402
import registered_radial as RR  # noqa: E402
import sa_cmr_core as C  # noqa: E402
import tn1_tn2_radial_val as T  # noqa: E402

X0, D_STOP, HALF_W = 9.0, 25.0, 3.0               # the registered scene
ALPHA_C = 0.10
METHODS = ("global_H", "corridor_K", "corridor_KG")


def segment_cells(a, b):
    """Cells whose closed unit square (centre = cell index) meets the segment from the centre of cell a to the centre of cell b."""
    (r0, c0), (r1, c1) = a, b
    out = set()
    for r in range(min(r0, r1) - 1, max(r0, r1) + 2):
        for c in range(min(c0, c1) - 1, max(c0, c1) + 2):
            if _segment_meets_square((r0, c0), (r1, c1), r, c):
                out.add((r, c))
    return out


def _segment_meets_square(p, q, r, c):
    """Liang-Barsky test of the segment p-q against the closed square [r - .5, r + .5] x [c - .5, c + .5]."""
    t0, t1 = 0.0, 1.0
    for d, lo, hi, s in ((q[0] - p[0], r - 0.5, r + 0.5, p[0]), (q[1] - p[1], c - 0.5, c + 0.5, p[1])):
        if d == 0:
            if s < lo or s > hi:
                return False
        else:
            ta, tb = (lo - s) / d, (hi - s) / d
            ta, tb = min(ta, tb), max(ta, tb)
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1 + 1e-12:
                return False
    return True


def swept_collides(path, occ):
    """True if an occupied cell lies on the path or on a segment between two consecutive path cells."""
    H, W = occ.shape
    cells = set(map(tuple, path))
    for a, b in zip(path[:-1], path[1:]):
        cells |= segment_cells(a, b)
    return any(0 <= r < H and 0 <= c < W and occ[r, c] for r, c in cells)


def collides_within(path, dist_m, d_min):
    """True if some path cell is within d_min metres of an occupied cell (dist_m: Euclidean distance to the nearest occupied cell)."""
    return any(dist_m[r, c] <= d_min + 1e-9 for r, c in path)


def distance_to_occupied(occ, res):
    """Distance in metres from every cell to the nearest occupied cell (inf if there is none)."""
    return distance_transform_edt(~occ) * res if occ.any() else np.full(occ.shape, np.inf)


def first_crossing_kt(sc, occ, K, S, G, d_min, planner):
    """First coarse index at which H_{K,T}(.; d_min) is 1 on a frame (KC if never)."""
    ob = occ.astype(np.uint8)
    return G4.first_crossing(lambda k: C.corridor_reachability_loss(sc, ob, K, S, G, G4.CGRID[k], res_m=G4.RES, d_min_m=d_min,
                                                                    planner_type=planner)[1], G4.KC)


def registered_k(rows_path, run, planner):
    """Registered coarse thresholds {method: (k, found, found_and_coll)} of a network (record tier, split 0, alpha_c 0.10)."""
    out = {}
    for r in csv.DictReader(open(rows_path)):
        if r["run"] == run and r["tier"] == "record" and r["split"] == "0" and abs(float(r["alpha_c"]) - ALPHA_C) < 1e-9 \
                and r["planner"] == planner and r["method"] in METHODS:
            out[r["method"]] = (int(r["k"]), float(r["pr_found"]), float(r["pr_found_and_coll"]))
    return out


def work(args):
    run, reg_rows, lat_rows, d_mins, stride = args
    t0 = time.time()
    geo = G4.make_geometry()
    K, S, G, _ = G4.masks(geo, D_STOP, HALF_W, X0)
    P = RR.concat_parts(T.prep_run(run, {}, part="val"), T.prep_run(run, {}, part="test"))
    n_val = max(b for _, b in P["slices"])
    lg_v, lb_v = (np.load(f"{run}/val_{x}.npy", mmap_mode="r") for x in ("logits", "labels"))
    lg_t, lb_t = (np.load(f"{run}/test_{x}.npy", mmap_mode="r") for x in ("logits", "labels"))
    test_idx = np.arange(0, lg_t.shape[0], stride)
    sc_t = {i: G4.project(np.asarray(lg_t[i], np.float64), geo, -np.inf) for i in test_idx}
    oc_t = {i: G4.project(np.asarray(lb_t[i], np.float64), geo, 0.0) > 0 for i in test_idx}
    dist_t = {i: distance_to_occupied(oc_t[i], G4.RES) for i in test_idx}
    fa = P["cur"]["fa_roi"]
    swept_rows, clr_rows, identity = [], [], []

    # part A: registered thresholds, A* and lattice
    for planner, path in (("astar", reg_rows), ("lattice", lat_rows)):
        for method, (k, f_reg, fc_reg) in registered_k(path, run, planner).items():
            g = G4.CGRID[k]
            f = np.zeros(len(test_idx), bool); cc = f.copy(); cs = f.copy()
            for j, i in enumerate(test_idx):
                p = P4.plan_path(sc_t[i], K, S, G, g, planner)
                f[j] = p is not None
                if f[j]:
                    cc[j] = P4.collides(p, oc_t[i]); cs[j] = swept_collides(p, oc_t[i])
            swept_rows.append(dict(run=run, planner=planner, method=method, k=k, found=f.mean(), found_and_coll=(f & cc).mean(),
                                   found_and_swept=(f & cs).mean(), swept_only_given_found=((cs & ~cc).sum() / f.sum()) if f.any() else np.nan))
            if stride == 1:
                identity.append(f"{run} {planner} {method} k={k} found {f.mean():.6f} vs {f_reg:.6f}; F&C {(f & cc).mean():.6f} vs {fc_reg:.6f}")

    # part B: recalibration at clearance d_min (A* graph)
    units = T.make_units(P["slices"], "record")
    val_frames = np.arange(n_val)
    sc_v = lambda i: G4.project(np.asarray(lg_v[i], np.float64), geo, -np.inf)
    oc_v = lambda i: G4.project(np.asarray(lb_v[i], np.float64), geo, 0.0) > 0
    k_by_d = {}
    for d in (0.0,) + tuple(d_mins):
        kf = np.array([first_crossing_kt(sc_v(i), oc_v(i), K, S, G, d, "astar") for i in val_frames])
        g = C.crc_select_threshold(G4.step_curves(kf, units), np.arange(G4.KC, dtype=float), ALPHA_C)
        k_by_d[d] = (int(g) if np.isfinite(g) else 0, bool(np.isfinite(g)))
    for d in (0.0,) + tuple(d_mins):
        k, ok = k_by_d[d]
        k0 = k_by_d[0.0][0]
        res = {}
        for tag, kk in (("own", k), ("k0", k0)):
            f = np.zeros(len(test_idx), bool); c = f.copy()
            for j, i in enumerate(test_idx):
                p = P4.plan_path(sc_t[i], K, S, G, G4.CGRID[kk], "astar")
                f[j] = p is not None
                c[j] = f[j] and collides_within(p, dist_t[i], d)
            res[tag] = (f, c)
        fk = G4.to_fine_index(k)
        pfa = float(np.nanmean(fa[n_val + test_idx, fk])) if fk is not None else 0.0
        clr_rows.append(dict(run=run, d_min=d, k=k, feasible=int(ok), found=res["own"][0].mean(), found_and_coll_d=(res["own"][0] & res["own"][1]).mean(),
                             found_and_coll_d_at_k0=(res["k0"][0] & res["k0"][1]).mean(), pfa_roi=pfa))
        if d == 0.0 and stride == 1:
            reg = registered_k(reg_rows, run, "astar")["corridor_KG"]
            identity.append(f"{run} recalibrated d_min 0: k={k} registered k={reg[0]}; found {res['own'][0].mean():.6f} vs {reg[1]:.6f}")
    print(f"{run}: {time.time() - t0:.0f} s", flush=True)
    return swept_rows, clr_rows, identity


def write_csv(path, rows):
    if os.path.exists(path):
        path = path[:-4] + f"_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(path, "x") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--registered_rows", required=True)
    ap.add_argument("--lattice_rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--d_min", nargs="+", type=float, default=[0.5, 1.0]); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    jobs = [(r, a.registered_rows, a.lattice_rows, tuple(a.d_min), a.stride) for r in a.runs]
    if a.jobs > 1:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            res = list(ex.map(work, jobs))
    else:
        res = [work(j) for j in jobs]
    sw = list(itertools.chain.from_iterable(r[0] for r in res)); cl = list(itertools.chain.from_iterable(r[1] for r in res))
    ident = list(itertools.chain.from_iterable(r[2] for r in res))
    print("written", write_csv(a.out + "_swept.csv", sw), write_csv(a.out + "_clearance.csv", cl))
    ip = a.out + "_identity.txt"
    if os.path.exists(ip):
        ip = a.out + f"_identity_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    with open(ip, "x") as fh:
        fh.write("\n".join(ident) + "\n")


if __name__ == "__main__":
    main()
