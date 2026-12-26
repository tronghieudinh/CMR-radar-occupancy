"""Registered RADIal evaluations for the supplement: the full 0-103 m range and the four alternative recording splits.

Purpose : (a) mode `full`: the TN2 ablation (V0-V4) and the G1/G2 rules of the main registered run, repeated with every variant weighting
          and every metric covering the whole 0-103 m range (vehicles beyond 50 m included); the OS-CFAR, temperature and LTS rows are
          left out because their bands are defined on 0-50 m. (b) mode `splits`: the same registered evaluation as the main run
          (ROI 0-50 m, all baselines) on the networks trained for the alternative splits split3001..split3004; each network
          calibrates on the validation part and is evaluated once on the test part of its own split (check P6.3 over five splits).
Guard   : the freeze tag must exist and the registered files must be unchanged (`registered_radial.check_freeze`).
Input   : run folders (val and test logits, labels, frame ids), the labels csv, the registered configuration, the freeze tag.
Output  : time-stamped, never overwritten files in --out, named full_* (mode full) or splits_* (mode splits): tn2_rows/summary,
          g1g2_rows/summary and, in mode splits, os_cfar_* and lts_*. The `run` column identifies the network.
Run     : python registered_radial_range_splits.py --mode full   --runs RUN [RUN ...] --labels_csv L --out DIR --freeze_tag TAG
          python registered_radial_range_splits.py --mode splits --runs RUN [RUN ...] --labels_csv L --out DIR --freeze_tag TAG
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import registered_radial as RR
import tn1_tn2_radial_val as T

FULL_ROI_M = 103.0


def configure(mode):
    """Set the module-level range and variants of the ablation code for `mode` ('full' or 'splits'); called in every worker."""
    T.SEGMENTED_VAL = mode == "splits"      # three of the four alternative splits cut validation recordings into segments
    if mode == "full":
        T.ROI_M = FULL_ROI_M
        T.use_variants("full")
    elif mode == "splits":
        T.ROI_M = 50.0
        T.use_variants("main")
    else:
        raise ValueError(f"unknown mode {mode}")


def work(args):
    """Evaluate one network: (TN2 rows, G1/G2 rows, OS-CFAR rows, temperature/LTS rows); the last two are empty in mode full."""
    mode, run, labels_csv, alphas, alpha_vehs, with_lts = args
    configure(mode)
    t0 = time.time()
    veh = T.read_vehicles(labels_csv)
    tn2, g12 = RR.evaluate_run(run, veh, alphas, alpha_vehs)
    osr, ltr = [], []
    if mode == "splits":
        o, l_ = RR.evaluate_scored(run, veh, alphas, with_lts=with_lts)
        osr, ltr = [r for v in o.values() for r in v], [r for v in l_.values() for r in v]
    print(f"{mode} {run}: {time.time() - t0:.0f} s", flush=True)
    return tn2, g12, osr, ltr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["full", "splits"], required=True)
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    ap.add_argument("--config", default=None); ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--no_lts", action="store_true", help="skip the LTS network in mode splits (needs PyTorch)")
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    alphas, alpha_vehs = RR.load_targets(a.config or os.path.join(a.repo, "v3", "plan", "config_prereg.yaml"))
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(a.mode, r, a.labels_csv, alphas, alpha_vehs, not a.no_lts) for r in a.runs]))
    n_tn2, n_g12, bad = RR.save_results(res, a.out, ts, prefix=f"{a.mode}_")
    print(f"{a.mode}: TN2 {n_tn2} rows (P2.1 violations: {bad}); G1/G2 {n_g12} rows; written to {a.out}")


if __name__ == "__main__":
    main()
