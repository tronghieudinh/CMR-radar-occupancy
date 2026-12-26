"""Post-hoc analysis after the freeze: realized P_M and P_FA on RADIal test with the camera blind zone left out.

Purpose : the RADIal labels mark the first meters ahead as occupied by convention (camera blind zone). This script recomputes the
          cell-level P_M and P_FA of the registered thresholds with all cells closer than a cut-off range removed, to show how much the
          convention changes the registered numbers. It is a dated addendum (see v3/results/addenda/README.md); it never replaces a
          registered number and does not recalibrate: the thresholds (grid index k) are taken from the registered row files.
Input   : registered tn2_rows_*.csv and g1g2_rows_*.csv (columns run, variant, tier, alpha, k), the run folders (test logits and labels).
Output  : one CSV, time-stamped and never overwritten: one row per registered row and cut-off with pm_cut, pfa_cut, pm_all, pfa_all
          (pm_all/pfa_all repeat the registered quantities, recomputed, so that cut-off 0 reproduces pm_roi and pfa_roi exactly).
Scope   : cell metrics only (vehicle miss is not recomputed); rules that change the score map (OS-CFAR, temperature, LTS) and the rule with two
          thresholds (crc_rangebin, one per range band) are not included.
Run     : python addendum_blind_zone.py --rows tn2_rows.csv g1g2_rows.csv --out OUT.csv [--cutoffs 0 6 9] [--roi 50] [--jobs 5]
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import tn1_tn2_radial_val as T

TWO_THRESHOLD_RULES = {"crc_rangebin"}      # one threshold per range band: the single index k of the row does not describe it


def cell_metrics(run, ks, cutoffs, roi_m=T.ROI_M):
    """{(k, cutoff): (pm, pfa)} on the test frames of `run`: per-frame fraction of occupied cells below the threshold and of free cells at or
    above it, over the rows with cutoff <= range <= roi_m, averaged over the frames that have such cells (as the registered pm_roi)."""
    lg = np.load(f"{run}/test_logits.npy", mmap_mode="r")
    lb = np.load(f"{run}/test_labels.npy", mmap_mode="r")
    ks = sorted(set(int(k) for k in ks))
    grid = T.GRID[ks]
    acc = {(k, c): ([], []) for k in ks for c in cutoffs}
    for i in range(lg.shape[0]):
        s = np.asarray(lg[i], np.float64); occ = np.asarray(lb[i]) > 0
        for c in cutoffs:
            rm = ((T.RANGE_M >= c) & (T.RANGE_M <= roi_m))[:, None]
            so, sf = np.sort(s[rm & occ]), np.sort(s[rm & ~occ])
            for j, k in enumerate(ks):
                acc[(k, c)][0].append(np.searchsorted(so, grid[j], "left") / so.size if so.size else np.nan)
                acc[(k, c)][1].append(1 - np.searchsorted(sf, grid[j], "left") / sf.size if sf.size else np.nan)
    return {key: (float(np.nanmean(a)) if np.isfinite(a).any() else np.nan, float(np.nanmean(b)) if np.isfinite(b).any() else np.nan)
            for key, (a, b) in ((k, (np.array(v[0]), np.array(v[1]))) for k, v in acc.items())}


def work(args):
    run, rows, cutoffs, roi_m = args
    m = cell_metrics(run, [r["k"] for r in rows], cutoffs, roi_m)
    out = []
    for r in rows:
        for c in cutoffs:
            pm, pfa = m[(int(r["k"]), c)]
            pm0, pfa0 = m[(int(r["k"]), 0.0)] if 0.0 in cutoffs else (np.nan, np.nan)
            out.append(dict(run=r["run"], variant=r["variant"], tier=r["tier"], alpha=r["alpha"], alpha_veh=r.get("alpha_veh", ""), k=r["k"],
                            cutoff_m=c, pm_cut=pm, pfa_cut=pfa, pm_all=pm0, pfa_all=pfa0))
    print(f"{run}: {len(out)} rows", flush=True)
    return out


def read_rows(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows += [r for r in csv.DictReader(f) if r.get("k", "") != "" and r.get("variant") not in TWO_THRESHOLD_RULES]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cutoffs", type=float, nargs="+", default=[0.0, 6.0, 9.0]); ap.add_argument("--roi", type=float, default=T.ROI_M)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; give a new file name")
    rows = read_rows(a.rows)
    by_run = {}
    for r in rows:
        by_run.setdefault(r["run"], []).append(r)
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(work, [(run, rs, a.cutoffs, a.roi) for run, rs in by_run.items()]))
    out = [r for x in res for r in x]
    with open(a.out, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"{len(out)} rows written to {a.out} (run at {time.strftime('%F %T')})")


if __name__ == "__main__":
    main()
