"""Registered evaluation on Boreas, online part (TN4): policies of Section IV on the weather drives.

Purpose : calibrate on the clear extra drives (pools clear_15 and clear_10, the latter without the five remnant-snow drives) and stream every weather drive (time order, 2 Hz) with the policies of g3_boreas.run_methods:
          static, fallback always on, feature and entropy triggers for each rho of the grid, oracle, and delayed online control
          (clipped and unclipped, delays 0, 1, 10, 40). One run per network (seed) of the stratified family trained on the original drives.
Units   : calibration units = 40-frame blocks cut inside each clear drive (clear drives: the 15 extra drives, or 10 for the sensitivity pool);
          calibration frames use the registered stride, weather streams use every frame.
Streams : the 10 earlier weather drives (7 shift, 3 rain), the 3 snow drives and the 2 low-light drives of the extra set.
Guard   : refuses to run without the freeze tag; new time-stamped files only.
Input   : export roots (folders <root>/<drive>/seed<s>/test_*), the registered configuration.
Output  : g3_rows_*.csv (one row per seed, drive, pool, alpha, policy; same columns as g3_boreas plus drive, seed, pool, weather_class,
          setting) and tn4_summary_*.csv (means over drives and seeds).
Run     : python registered_boreas_tn4.py --export_roots R1 R2 ... --out DIR --freeze_tag TAG [--stride 4] [--jobs 18]
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

import g3_boreas as G
import registered_boreas as RB
import registered_radial as RR

SEEDS = [2026, 2027, 2028, 2029, 2030]


def find_export(roots, drive, seed):
    """Folder <root>/<drive>/seed<seed> holding test_logits.npy, searched in the given export roots."""
    for r in roots:
        f = f"{r}/{drive}/seed{seed}"
        if os.path.exists(f"{f}/test_logits.npy"):
            return f
    raise FileNotFoundError(f"no export of {drive} seed {seed} in {roots}")


def drive_lists(config_path):
    """(clear drives of the primary pool, clear drives of the sensitivity pool, weather drives with their class)."""
    ex = yaml.safe_load(open(config_path))["boreas"]["extra_drives"]
    clear = [f"boreas-{d}" for d in ex["nominal_pool_add"]]
    remnant = {f"boreas-{d}" for d in ex["remnant_snow_5"]}
    weather = {f"boreas-{d}": "shift_or_rain" for d in ex["weather_old"]}
    weather.update({f"boreas-{d}": "snow" for d in ex["weather_snow"]})
    weather.update({f"boreas-{d}": "low_light" for d in ex["low_light"]})
    return clear, [d for d in clear if d not in remnant], weather


def curves_task(args):
    roots, drive, seed, stride = args
    return (drive, seed, RB.load_curves(find_export(roots, drive, seed), "test", stride))


def assemble_cal(curves, drives, stride):
    """One calibration stream from the per-drive curves, with the units cut inside each drive."""
    parts = [curves[d] for d in drives]
    block = max(1, G.BLOCK // stride)
    units = np.stack([p["loss"][a:a + block, :G.KF + 1].mean(0) for p in parts for a in range(0, len(p["loss"]) - block + 1, block)])
    cal = {k: np.concatenate([p[k] for p in parts]) for k in ("loss", "fa", "feats", "ratio", "valid")}
    cal["units"] = units
    cal["ids"] = [i for p in parts for i in p["ids"]]
    return cal


def tn4_rows(cal_curves, stream_curves, clear_pools, weather, seed, alphas, stride):
    """Rows of every pool, weather drive and alpha for one seed."""
    rows = []
    for pool, drives in clear_pools.items():
        cal = assemble_cal(cal_curves, drives, stride)
        for d, cls in weather.items():
            for al in alphas:
                for r in G.run_methods(cal, stream_curves[d], al):
                    rows.append(dict(r, drive=d, seed=seed, pool=pool, weather_class=cls, setting="centre"))
    return rows


def summarise(rows):
    g = {}
    for r in rows:
        g.setdefault((r["pool"], r["alpha"], r["method"]), []).append(r)
    out = []
    for (pool, al, m), rs in sorted(g.items()):
        d = dict(pool=pool, alpha=al, method=m, pairs=len(rs))
        for k in ("ratio_clean", "pfa", "deg_rate", "frac_fallback"):
            v = np.array([r[k] for r in rs], float)
            d[k] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        if m.startswith("aci_unclipped"):
            d["within_bound_rate"] = float(np.mean([r["within_bound"] for r in rs]))
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export_roots", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freeze_tag", required=True); ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=18); ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    cfg = os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")
    alphas = yaml.safe_load(open(cfg))["boreas"]["alpha_safe_abs"]
    clear, clear_sens, weather = drive_lists(cfg)
    tasks = [(a.export_roots, d, s, a.stride) for s in a.seeds for d in clear] + [(a.export_roots, d, s, 1) for s in a.seeds for d in weather]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(curves_task, tasks))
    print(f"curves: {len(res)} drive-seeds in {time.time() - t0:.0f} s", flush=True)
    by = {}
    for d, s, c in res:
        by.setdefault((s, d in weather), {})[d] = c
    rows = []
    for s in a.seeds:
        rows += tn4_rows(by[(s, False)], by[(s, True)], {"clear_15": clear, "clear_10": clear_sens}, weather, s, alphas, a.stride)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    RR.write_new(f"{a.out}/g3_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/tn4_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
