"""Selection on a separate set with an extended grid, and stability of a same-data selection (addendum B40, RADIal, Critical 2).

Purpose : (a) repeat the selection split of addendum B27 (6 recordings select the loss parameters, 12 calibrate, the test recordings
          evaluate) on a wider grid of (r0, mu), so that the choice is not forced to a corner, and on any set of networks;
          (b) measure how stable a same-data selection is. The selection rule is: calibrate every candidate on all validation recordings,
          score it in sample, and take the candidate with the lowest PFA among those whose own loss is at most alpha. Delta-hat is the
          share of the leave-one-recording-out subsets whose choice differs from the choice on all recordings. If the selection is a
          symmetric function of the units and the loss is at most 1, the expected loss of a new unit is at most alpha + delta (Supplement I).
Grid    : r0 in {5, 8, 10, 15, 25, 40} m, mu in {0, 0.25, 0.5, 0.75, 0.9}; kappa 0.5, c_min 2, ROI 0-50 m.
Identity: the registered candidate (r0 25 m, mu 0.5) calibrated on all recordings must equal the V3a rows of the registered TN2 run
          that belongs to the networks given (own loss and PFA, 1e-9); otherwise the run stops.
Input   : --runs, --registered_rows (tn2 rows of the same networks), --out, --freeze_tag.
Output  : selection_rows_<ts>.csv, selection_summary_<ts>.csv (as B27), stability_rows_<ts>.csv, stability_summary_<ts>.csv.
Run     : python addendum_radial_selection_stability.py --runs RUN [RUN ...] --registered_rows CSV --out DIR --freeze_tag TAG [--jobs 4]
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import addendum_radial_selection_split as S
import registered_radial as RR
import tn1_tn2_radial_val as T

R0S, MUS = (5.0, 8.0, 10.0, 15.0, 25.0, 40.0), (0.0, 0.25, 0.5, 0.75, 0.9)
ALPHAS = (0.08, 0.10)


def use_extended_grid():
    """Replace the candidate grid of the B27 module in place (its functions read these module-level objects)."""
    S.R0S, S.MUS = R0S, MUS
    S.GRID_VARIANTS.clear()
    S.GRID_VARIANTS.update({S.name_of(r0, mu): dict(r_max=50.0, r0=r0, mu=mu, beta=0.5) for r0 in R0S for mu in MUS})
    S.use_grid_variants()


def insample_choice(P, units, alpha, names):
    """Candidate with the lowest in-sample PFA among those with own loss <= alpha when calibrated and scored on the same units."""
    k = S.calibrate(P, units, alpha, names)
    frames = S.frames_of(units)
    scores = {n: S.score(P, frames, k[n], n) for n in names}
    return S.choose(scores, alpha)[0]


def leave_one_out_stability(choice_fn, units):
    """(choice on all units, number of leave-one-unit-out subsets whose choice differs, number of subsets)."""
    full = choice_fn(units)
    changed = sum(choice_fn(units[:j] + units[j + 1:]) != full for j in range(len(units)))
    return full, changed, len(units)


def stability_rows(P, run, alphas=ALPHAS):
    names = list(S.GRID_VARIANTS)
    out = []
    for al in alphas:
        full, changed, n = leave_one_out_stability(lambda u: insample_choice(P, u, al, names), list(P["slices"]))
        out.append(dict(run=run, alpha=al, full_choice=full, n_changed=changed, n_subsets=n, delta_hat=changed / n,
                        full_is_registered=int(full == S.REGISTERED)))
    return out


def stability_summary(rows):
    out = []
    for al in sorted({r["alpha"] for r in rows}):
        rs = [r for r in rows if r["alpha"] == al]
        d = np.array([r["delta_hat"] for r in rs])
        out.append(dict(alpha=al, networks=len(rs), delta_mean=float(d.mean()), delta_max=float(d.max()), share_networks_delta0=float((d == 0).mean()),
                        share_full_is_registered=float(np.mean([r["full_is_registered"] for r in rs])),
                        share_at_grid_edge=float(np.mean([S.GRID_VARIANTS[r["full_choice"]]["r0"] in (R0S[0], R0S[-1]) or
                                                          S.GRID_VARIANTS[r["full_choice"]]["mu"] in (MUS[0], MUS[-1]) for r in rs]))))
    return out


def edge_share(rows):
    """Share of the splits in which the chosen candidate lies at the edge of the grid (smallest or largest r0 or mu)."""
    return float(np.mean([r["chosen_r0"] in (R0S[0], R0S[-1]) or r["chosen_mu"] in (MUS[0], MUS[-1]) for r in rows]))


def work(args):
    run, = args
    t0 = time.time()
    use_extended_grid()
    P = RR.concat_parts(T.prep_run(run, {}, part="val"), T.prep_run(run, {}, part="test"))
    rows, ident, stab = S.network_rows(P, run), S.identity_rows(P, run), stability_rows(P, run)
    print(f"{run}: {len(P['ids'])} frames, {time.time() - t0:.0f} s", flush=True)
    return rows, ident, stab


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
    rows = [r for rr, _, _ in res for r in rr]
    ident = [r for _, i, _ in res for r in i]
    stab = [r for _, _, s in res for r in s]
    use_extended_grid()
    print("identity check passed for", S.check_identity(ident, list(csv.DictReader(open(a.registered_rows)))), "rows", flush=True)
    summ = S.summarise(rows)
    for d in summ:
        d["share_chosen_at_grid_edge"] = edge_share([r for r in rows if r["alpha"] == d["alpha"]])
    RR.write_new(f"{a.out}/selection_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/selection_summary_{ts}.csv", summ)
    RR.write_new(f"{a.out}/stability_rows_{ts}.csv", stab)
    RR.write_new(f"{a.out}/stability_summary_{ts}.csv", stability_summary(stab))
    print(f"{len(rows)} selection rows and {len(stab)} stability rows written to {a.out}")


if __name__ == "__main__":
    main()
