"""Selection rule R2 with a common yardstick, on the networks trained on the registered split (addendum B43).

Purpose : the rule of addendum B27 compares candidates by their own loss, which is not comparable (addendum B41). Rule R2 measures
          every candidate, at its calibrated threshold, with the registered loss on the selection recordings. Here R2 is applied to the
          networks of the registered split with the random 6/12 splits of the validation recordings of B27 and the grid of B40.
Identity: the registered candidate calibrated on all 18 validation recordings must equal the V3a rows of the registered TN2 run
          that belongs to the networks given (own loss and PFA, 1e-9).
Input   : --runs, --registered_rows (tn2 rows of the same networks), --out, --freeze_tag.
Output  : r2_rows_<ts>.csv (one row per network, split and alpha) and r2_summary_<ts>.csv.
Run     : python addendum_radial_selection_r2.py --runs RUN [RUN ...] --registered_rows CSV --out DIR --freeze_tag TAG [--jobs 4]
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import addendum_radial_selection_split as S
import addendum_radial_selection_stability as A
import addendum_radial_selection_threeway as W
import registered_radial as RR
import tn1_tn2_radial_val as T

ALPHAS = (0.08, 0.10)


def network_rows(P, run, alphas=ALPHAS, n_splits=S.N_SPLITS, n_sel=S.N_SEL, seed=S.SEED):
    """Rows of one network: the splits of addendum B27 with rule R2 (selection recordings S, calibration recordings C, the test recordings)."""
    names = list(S.GRID_VARIANTS)
    rng = np.random.default_rng(seed)
    R = len(P["slices"])
    rows = []
    for sp in range(n_splits):
        perm = rng.permutation(R)
        sel = [P["slices"][r] for r in sorted(perm[:n_sel])]
        cal = [P["slices"][r] for r in sorted(perm[n_sel:])]
        for al in alphas:
            rows.append(dict(run=run, split=sp, alpha=al, **W.common_yardstick_row(P, cal, sel, P["test_units"], al, names)))
    return rows


def summarise(rows):
    out = []
    for al in sorted({r["alpha"] for r in rows}):
        rs = [r for r in rows if r["alpha"] == al]
        d = dict(alpha=al, rows=len(rs), constraint_met=float(np.mean([r["r2_constraint_met"] for r in rs])),
                 share_registered_chosen=float(np.mean([r["r2_chosen"] == S.REGISTERED for r in rs])),
                 share_corner_r5_m0_9=float(np.mean([r["r2_chosen"] == "r5_m0.90" for r in rs])),
                 share_at_grid_edge=float(np.mean([r["r2_r0"] in (A.R0S[0], A.R0S[-1]) or r["r2_mu"] in (A.MUS[0], A.MUS[-1]) for r in rs])),
                 share_rows_yard_over_1=float(np.mean([r["r2_yard_ratio_rec"] > 1 + 1e-12 for r in rs])))
        for k in ("r2_yard_ratio_rec", "r2_own_ratio_pooled", "r2_pfa", "r2_pm_roi"):
            d[k] = float(np.mean([r[k] for r in rs]))
        d["yard_max_over_networks"] = float(max(np.mean([r["r2_yard_ratio_rec"] for r in rs if r["run"] == run]) for run in {r["run"] for r in rs}))
        out.append(d)
    return out


def work(args):
    run, = args
    t0 = time.time()
    A.use_extended_grid()
    P = RR.concat_parts(T.prep_run(run, {}, part="val"), T.prep_run(run, {}, part="test"))
    rows, ident = network_rows(P, run), S.identity_rows(P, run)
    print(f"{run}: {len(P['ids'])} frames, {time.time() - t0:.0f} s", flush=True)
    return rows, ident


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--registered_rows", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r,) for r in a.runs]))
    A.use_extended_grid()
    print("identity check passed for", S.check_identity([i for _, ii in res for i in ii], list(csv.DictReader(open(a.registered_rows)))), "rows", flush=True)
    rows = [r for rr, _ in res for r in rr]
    RR.write_new(f"{a.out}/r2_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/r2_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
