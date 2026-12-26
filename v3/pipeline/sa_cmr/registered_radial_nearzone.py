"""Secondary registered analysis on RADIal: calibrate and evaluate with the zone close to the vehicle left out.

Purpose : the RADIal annotation marks the cells just ahead of the vehicle occupied by convention (camera blind zone). This script repeats
          the registered RADIal evaluation (TN2 ablation V0-V4 and the G1/G2 rules) with every cell closer than --r_min treated as outside
          the region of interest, in the loss (weights, front edge, vehicle branch) and in all metrics, and recalibrates the thresholds.
          It is a sensitivity analysis next to the primary registered run; it replaces no number of it.
Method  : the range of the rows below r_min is set to infinity, which removes them from the occupied set and from the front-edge layer
          of the beta-safe weights and from the ROI masks of the metrics; vehicles closer than r_min are dropped. No registered file is edited.
Guard   : a freeze tag of this analysis must exist and the registered files must be unchanged since it (`registered_radial.check_freeze`).
Input   : run folders (val and test logits and labels), the labels csv, the registered configuration, the tag, --r_min (default 9 m).
Output  : time-stamped, never overwritten files in --out named nearzone_*: tn2_rows/summary, g1g2_rows/summary. OS-CFAR, band temperature,
          and LTS are not repeated (their bands are defined on 0-50 m).
Run     : python registered_radial_nearzone.py --runs RUN [RUN ...] --labels_csv L --out DIR --freeze_tag TAG [--r_min 9]
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import registered_radial as RR
import tn1_tn2_radial_val as T

_ORIGINAL_RANGE = T.RANGE_M.copy()
_read_vehicles = T.read_vehicles


def configure(r_min):
    """Treat the rows closer than r_min as outside the region of interest (r_min = 0 restores the registered setting)."""
    rm = _ORIGINAL_RANGE.copy()
    rm[rm < r_min] = np.inf
    T.RANGE_M = rm
    T.ROW_RANGE = np.repeat(rm[:, None], T.COLS, axis=1)
    T.read_vehicles = lambda path: _drop_near_vehicles(_read_vehicles(path), rm)


def _drop_near_vehicles(veh, rm):
    out = {}
    for fid, cells in veh.items():
        keep = [(r, c) for r, c in cells if np.isfinite(rm[r])]
        if keep:
            out[fid] = keep
    return out


def work(args):
    run, labels_csv, alphas, alpha_vehs, r_min = args
    configure(r_min)
    t0 = time.time()
    tn2, g12 = RR.evaluate_run(run, T.read_vehicles(labels_csv), alphas, alpha_vehs)
    print(f"nearzone {r_min:g} m {run}: {time.time() - t0:.0f} s", flush=True)
    return tn2, g12, [], []


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    ap.add_argument("--config", default=None); ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--r_min", type=float, default=9.0)
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    alphas, alpha_vehs = RR.load_targets(a.config or os.path.join(a.repo, "v3", "plan", "config_prereg.yaml"))
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r, a.labels_csv, alphas, alpha_vehs, a.r_min) for r in a.runs]))
    n_tn2, n_g12, bad = RR.save_results(res, a.out, ts, prefix="nearzone_")
    print(f"nearzone r_min={a.r_min:g} m: TN2 {n_tn2} rows (P2.1 violations: {bad}); G1/G2 {n_g12} rows; written to {a.out}")


if __name__ == "__main__":
    main()
