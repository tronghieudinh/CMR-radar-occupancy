"""Registered evaluation on Boreas, planning part (TN5): corridor losses with drives as units, leave-one-drive-out networks.

Purpose : for each network that left drive j out, choose the thresholds of the six planning methods (cost map only, fixed logit 0, global
          H, corridor H_K, goal-consistent H_{K,T}, direct LTT) from the clear drives (units = drives, as in registered_boreas.py) and
          measure path found, collisions, and PFA on drive j. Boreas labels come from lidar, so a collision is a measured obstacle.
Cost    : planning one frame at every threshold takes about 0.8 core-seconds, so frames are sampled with a registered stride
          (calibration drives: every 20th frame, drive j: every 10th); one planner (A*) is registered, the lattice is optional.
Pools   : primary 25 (9 other original drives + 15 clear extra drives) and sensitivity 20, as in registered_boreas.py.
Scene   : corridor from 0 m, stopping distance 25 m, half-width 3 m (35 m and 6 m are sensitivity values, run with --d_stop/--half).
Guard   : refuses to run without the freeze tag; new time-stamped files only.
Output  : g4_boreas_rows_*.csv and g4_boreas_summary_*.csv (one row per net, pool, alpha_c, method, planner).
Run     : python registered_boreas_tn5.py --lodo_root R --new_root N --out DIR --freeze_tag TAG [--jobs 18]
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

import g4_planning as G4
import registered_boreas as RB
import registered_radial as RR

KEYS = ("kH", "kK", "kKG", "found", "coll")


def sample(n, stride):
    """Frame indices kept from a stream of n frames."""
    return np.arange(0, n, stride)


def fa_curves(folder, part, idx):
    """False-alarm curves on the fine grid (share of free cells with score >= threshold) of the frames `idx`."""
    lg = np.load(f"{folder}/{part}_logits.npy", mmap_mode="r"); lb = np.load(f"{folder}/{part}_labels.npy", mmap_mode="r")
    out = np.full((len(idx), len(G4.FINE)), np.nan)
    for r, i in enumerate(idx):
        free = np.sort(np.asarray(lg[i], np.float64)[np.asarray(lb[i]) == 0])
        if free.size:
            out[r] = 1 - np.searchsorted(free, G4.FINE, "left") / free.size
    return out


def drive_task(args):
    """(key, folder, part, idx, scene, planners, with_fa) -> (key, planning arrays, optional fa curves) for one calibration or evaluation set."""
    key, folder, part, idx, scene, planners, with_fa = args
    arrs = G4.plan_frames(folder, part, idx, scene, "boreas", planners)
    return key, dict(zip(KEYS, arrs)), (fa_curves(folder, part, idx) if with_fa else None)


def net_tasks(held_out, seed, lodo_root, new_root, config_path, scene, planners, stride_cal, stride_eval):
    """Tasks for one network: other original drives (val part of the LODO run), clear extra drives (exports), drive j (test part)."""
    run = f"{lodo_root}/{held_out}/runs/seed{seed}"
    ids = [l.strip() for l in open(f"{run}/frame_ids_val.txt") if l.strip()]
    tasks = []
    for a, b in G4.drive_slices(ids):
        d = G4.drive_of(ids[a])
        tasks.append(((held_out, seed, d), run, "val", a + sample(b - a, stride_cal), scene, planners, False))
    originals = sorted(os.path.basename(x) for x in glob.glob(f"{lodo_root}/boreas-*"))
    for d in RB.pools(config_path, originals, held_out)["primary_25"]:
        hits = glob.glob(f"{new_root}/{held_out}/b*/{d}/seed{seed}")
        if hits:
            n = np.load(f"{hits[0]}/test_logits.npy", mmap_mode="r").shape[0]
            tasks.append(((held_out, seed, d), hits[0], "test", sample(n, stride_cal), scene, planners, False))
    n = np.load(f"{run}/test_logits.npy", mmap_mode="r").shape[0]
    tasks.append(((held_out, seed, "EVAL"), run, "test", sample(n, stride_eval), scene, planners, True))
    return tasks


def assemble(parts, drives, planners):
    """One P from the per-drive planning arrays of `drives` (calibration, contiguous ranges = units) followed by the evaluation frames."""
    cal = [parts[d] for d in drives]
    P = {k: np.concatenate([c[0][k] for c in cal] + [parts["EVAL"][0][k]]) for k in KEYS}
    sizes = [len(c[0]["kH"]) for c in cal]
    edges = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    units = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
    n_eval = len(parts["EVAL"][0]["kH"])
    fa = np.concatenate([np.zeros((edges[-1], len(G4.FINE))), parts["EVAL"][1]])
    P["cur"] = {"fa_roi": fa}
    P["planners"] = planners
    return P, units, np.arange(edges[-1], edges[-1] + n_eval)


def net_rows(held_out, seed, parts, pools, alphas, planners, delta=0.1):
    rows = []
    for pool, drives in pools.items():
        have = [d for d in drives if d in parts]
        P, units, fe = assemble(parts, have, planners)
        for r in G4.select_rows(P, f"{pool}:{held_out}/seed{seed}", 0, units, fe, "record", alphas, delta, planners):
            rows.append(dict(r, pool=pool, held_out=held_out, seed=seed))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lodo_root", required=True); ap.add_argument("--new_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freeze_tag", required=True); ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--stride_cal", type=int, default=None); ap.add_argument("--stride_eval", type=int, default=None)
    ap.add_argument("--d_stop", type=float, default=25.0); ap.add_argument("--half", type=float, default=3.0)
    ap.add_argument("--planners", nargs="+", default=["astar"]); ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    cfg = os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")
    c = yaml.safe_load(open(cfg))
    alphas, delta = c["corridor_tn5"]["alpha_c_list"], c["corridor_tn5"]["ltt_delta"]
    scene, planners = (c["corridor_tn5"]["boreas"]["x0_m"], a.d_stop, a.half), tuple(a.planners)
    reg = c["boreas"]["registered_tn5"]
    a.stride_cal, a.stride_eval = a.stride_cal or reg["frame_stride_cal"], a.stride_eval or reg["frame_stride_eval"]
    drives = sorted(os.path.basename(d) for d in glob.glob(f"{a.lodo_root}/boreas-*"))
    nets = [(d, s) for d in drives for s in a.seeds]
    tasks = [t for d, s in nets for t in net_tasks(d, s, a.lodo_root, a.new_root, cfg, scene, planners, a.stride_cal, a.stride_eval)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(drive_task, tasks))
    print(f"planning arrays: {len(res)} sets in {time.time() - t0:.0f} s", flush=True)
    by = {}
    for (j, s, d), arrs, fa in res:
        by.setdefault((j, s), {})[d] = (arrs, fa)
    originals = drives
    rows = []
    for (j, s), parts in by.items():
        rows += net_rows(j, s, parts, RB.pools(cfg, originals, j), alphas, planners, delta)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    RR.write_new(f"{a.out}/g4_boreas_rows_{ts}.csv", rows)
    summ = G4.summarise(rows)                      # `run` carries the pool ("<pool>:<drive>/seed<s>"), so pools are never mixed
    RR.write_new(f"{a.out}/g4_boreas_summary_{ts}.csv", summ)
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
