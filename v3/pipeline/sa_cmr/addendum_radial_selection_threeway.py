"""Loss parameters chosen on a selection set of networks that never saw it, calibration and test untouched (addendum B42).

Purpose : networks trained on the three-way split (51 training recordings, 6 selection recordings, the registered 18 calibration and 16
          test recordings) are read from folders with the parts val (calibration), sel (selection), and test. For every network and
          alpha the candidates (r0, mu) of the grid of addendum B40 are calibrated on the 18 calibration recordings and scored on the 6
          selection recordings; the candidate chosen by the rule of addendum B27 is evaluated on the test recordings, together with
          the registered candidate (r0 25 m, mu 0.5). The checkpoint of each network was itself chosen on the selection recordings.
Rule R2 : the rule of B27 compares candidates by their own loss, which is not comparable across candidates (addendum B41). Rule R2 measures
          every candidate, at its calibrated threshold, with the registered loss (r0 25 m, mu 0.5) on the selection recordings and takes the lowest
          PFA among those at most alpha (none: the lowest registered loss); the chosen candidate is evaluated on the test recordings.
Input   : --runs (folders written by split_selection_exports.py), --out, --freeze_tag.
Output  : threeway_rows_<ts>.csv (one row per network and alpha) and threeway_summary_<ts>.csv.
Run     : python addendum_radial_selection_threeway.py --runs RUN [RUN ...] --out DIR --freeze_tag TAG [--jobs 4]
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import addendum_radial_selection_split as S
import addendum_radial_selection_stability as A
import registered_radial as RR
import tn1_tn2_radial_val as T

ALPHAS = (0.06, 0.08, 0.10)


def load_three(run):
    """One P holding the calibration frames first, then the selection frames, then the test frames; returns (P, selection units)."""
    Pc, Ps, Pt = (T.prep_run(run, {}, part=p) for p in ("val", "sel", "test"))
    P1 = RR.concat_parts(Pc, Ps)
    sel_units = P1["test_units"]
    return RR.concat_parts(P1, Pt), sel_units


def common_yardstick_row(P, cal_units, sel_units, test_units, alpha, names):
    """Rule R2: calibrate every candidate on the calibration units, score it on the selection units with the registered loss, choose."""
    k_cal = S.calibrate(P, cal_units, alpha, names)
    fs = S.frames_of(sel_units)
    scores = {n: (float(P["cur"][S.REGISTERED][fs, k_cal[n]].mean()), float(np.nanmean(P["cur"]["fa_roi"][fs, k_cal[n]]))) for n in names}
    best, met = S.choose(scores, alpha)
    k, ft = k_cal[best], S.frames_of(test_units)
    own, pfa = S.score(P, ft, k, best)
    yard = float(np.mean([P["cur"][S.REGISTERED][T.unit_frames(u), k].mean() for u in test_units]))
    return dict(r2_chosen=best, r2_r0=S.GRID_VARIANTS[best]["r0"], r2_mu=S.GRID_VARIANTS[best]["mu"], r2_constraint_met=int(met),
                r2_sel_yard_ratio=scores[best][0] / alpha, r2_yard_ratio_rec=yard / alpha, r2_own_ratio_pooled=own / alpha, r2_pfa=pfa,
                r2_pm_roi=float(np.nanmean(P["cur"]["miss_roi"][ft, k])))


def network_rows(P, sel_units, run, alphas=ALPHAS):
    names = list(S.GRID_VARIANTS)
    return [dict(run=run, n_cal=len(P["slices"]), n_sel=len(sel_units), n_test=len(P["test_units"]),
                 **S.split_row(P, P["slices"], sel_units, P["test_units"], al, names),
                 **common_yardstick_row(P, P["slices"], sel_units, P["test_units"], al, names)) for al in alphas]


def work(args):
    run, = args
    t0 = time.time()
    A.use_extended_grid()
    P, sel_units = load_three(run)
    rows = network_rows(P, sel_units, run)
    print(f"{run}: {len(P['ids'])} frames, {time.time() - t0:.0f} s", flush=True)
    return rows


def summarise(rows):
    """Per alpha: means over networks of the chosen and registered candidate, shares, and the number of networks above the target."""
    out = []
    for al in sorted({r["alpha"] for r in rows}):
        rs = [r for r in rows if r["alpha"] == al]
        d = dict(alpha=al, networks=len(rs), constraint_met=float(np.mean([r["constraint_met"] for r in rs])),
                 share_registered_chosen=float(np.mean([r["chosen"] == S.REGISTERED for r in rs])),
                 share_chosen_at_grid_edge=A.edge_share(rs))
        for k in ("chosen_own_ratio_rec", "chosen_pfa", "registered_own_ratio_rec", "registered_pfa", "registered_pm_roi", "chosen_pm_roi"):
            d[k] = float(np.mean([r[k] for r in rs]))
        d["chosen_networks_over_1"] = int(sum(r["chosen_own_ratio_rec"] > 1 + 1e-12 for r in rs))
        d["registered_networks_over_1"] = int(sum(r["registered_own_ratio_rec"] > 1 + 1e-12 for r in rs))
        d["pfa_chosen_minus_registered"] = d["chosen_pfa"] - d["registered_pfa"]
        d["r2_share_registered_chosen"] = float(np.mean([r["r2_chosen"] == S.REGISTERED for r in rs]))
        d["r2_share_at_grid_edge"] = float(np.mean([r["r2_r0"] in (A.R0S[0], A.R0S[-1]) or r["r2_mu"] in (A.MUS[0], A.MUS[-1]) for r in rs]))
        d["r2_share_corner_r5_m0.9"] = float(np.mean([r["r2_chosen"] == "r5_m0.90" for r in rs]))
        d["r2_networks_over_1"] = int(sum(r["r2_yard_ratio_rec"] > 1 + 1e-12 for r in rs))
        for k in ("r2_yard_ratio_rec", "r2_own_ratio_pooled", "r2_pfa", "r2_pm_roi"):
            d[k] = float(np.mean([r[k] for r in rs]))
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freeze_tag", required=True); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        rows = [r for rr in ex.map(work, [(r,) for r in a.runs]) for r in rr]
    RR.write_new(f"{a.out}/threeway_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/threeway_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
