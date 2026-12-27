"""Loss parameters chosen on a selection set that is disjoint from the calibration recordings (addendum B27, RADIal).

Purpose : r0 and mu of the safe loss were fixed on the same 18 validation recordings that calibrate the threshold. Here the 18 recordings
          are split at random into a selection set S (6 recordings) and a calibration set C (12 recordings). For every candidate
          (r0, mu) of a registered grid, the CRC threshold is calibrated on C and scored on S; the candidate with the lowest PFA on S whose
          own loss on S is at most alpha is chosen (if none qualifies, the one with the lowest own loss on S). The chosen candidate is
          calibrated on C once more, and evaluated on the test recordings. The registered candidate (r0 25 m, mu 0.5) is calibrated and
          evaluated on the same C for a paired comparison.
Grid    : r0 in {15, 25, 40} m and mu in {0, 0.25, 0.5, 0.75}; kappa 0.5 and c_min 2 as registered; ROI 0-50 m.
Networks: the last-epoch checkpoints (no checkpoint selection; addendum B9), ten networks; 20 random splits (seed 2026) per network.
Identity: calibrating the registered candidate on all 18 recordings must equal the V3a rows of the last-epoch TN2 run (own loss and PFA, 1e-9).
Input   : --runs (run folders with val/test logits and labels), --registered_rows (lastepoch tn2 rows), --out, --freeze_tag.
Output  : selection_rows_<ts>.csv (one row per network, split and alpha) and selection_summary_<ts>.csv (means, chosen-candidate counts).
Run     : python addendum_radial_selection_split.py --runs RUN [RUN ...] --registered_rows CSV --out DIR --freeze_tag TAG
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import registered_radial as RR
import sa_cmr_core as C
import tn1_tn2_radial_val as T

R0S, MUS = (15.0, 25.0, 40.0), (0.0, 0.25, 0.5, 0.75)
REGISTERED = "r25_m0.50"
ALPHAS = (0.08, 0.10)
N_SEL, N_SPLITS, SEED = 6, 20, 2026


def name_of(r0, mu):
    return f"r{int(r0)}_m{mu:.2f}"


GRID_VARIANTS = {name_of(r0, mu): dict(r_max=50.0, r0=r0, mu=mu, beta=0.5) for r0 in R0S for mu in MUS}


def use_grid_variants():
    """Switch the variant set of tn1_tn2_radial_val in place to the 12 candidates (the module-level code reads T.VARIANTS)."""
    T.VARIANTS.clear()
    T.VARIANTS.update(GRID_VARIANTS)


def unit_means(P, units, name):
    """Mean loss curve of the variant over the frames of each unit (rows: units)."""
    return np.stack([P["cur"][name][T.unit_frames(u)].mean(0) for u in units])


def frames_of(units):
    return np.concatenate([T.unit_frames(u) for u in units])


def calibrate(P, units, alpha, names):
    """Grid index of the CRC threshold of every candidate calibrated on `units`; -1 marks an infeasible candidate (threshold -inf is index 0)."""
    return {n: T.gamma_index(C.crc_select_threshold(unit_means(P, units, n), T.GRID, alpha)) for n in names}


def score(P, frames, k, name):
    """Own loss and PFA of the candidate at grid index k on the frames."""
    return float(P["cur"][name][frames, k].mean()), float(np.nanmean(P["cur"]["fa_roi"][frames, k]))


def choose(sel_scores, alpha):
    """Lowest PFA among the candidates with own loss <= alpha on S; none qualifies: lowest own loss. Ties go to the first in grid order."""
    ok = [n for n, (own, _) in sel_scores.items() if own <= alpha + 1e-12]
    if ok:
        return min(ok, key=lambda n: sel_scores[n][1]), True
    return min(sel_scores, key=lambda n: sel_scores[n][0]), False


def split_row(P, cal_units, sel_units, test_units, alpha, names):
    """One row: choice on S, evaluation of the chosen and of the registered candidate (both calibrated on C) on the test recordings."""
    k_cal = calibrate(P, cal_units, alpha, names)
    fs = frames_of(sel_units)
    sel = {n: score(P, fs, k_cal[n], n) for n in names}
    best, met = choose(sel, alpha)
    ft = frames_of(test_units)
    out = dict(alpha=alpha, chosen=best, chosen_r0=GRID_VARIANTS[best]["r0"], chosen_mu=GRID_VARIANTS[best]["mu"], constraint_met=int(met),
               sel_own_ratio=sel[best][0] / alpha, sel_pfa=sel[best][1])
    for tag, n in (("chosen", best), ("registered", REGISTERED)):
        k = k_cal[n]
        own, pfa = score(P, ft, k, n)
        per_rec = float(np.mean([P["cur"][n][T.unit_frames(u), k].mean() for u in test_units]))
        out.update({f"{tag}_k": k, f"{tag}_own_ratio_pooled": own / alpha, f"{tag}_own_ratio_rec": per_rec / alpha, f"{tag}_pfa": pfa,
                    f"{tag}_pm_roi": float(np.nanmean(P["cur"]["miss_roi"][ft, k])),
                    f"{tag}_registered_loss_ratio": float(P["cur"][REGISTERED][ft, k].mean() / alpha)})
    return out


def network_rows(P, run, alphas=ALPHAS, n_splits=N_SPLITS, n_sel=N_SEL, seed=SEED):
    """Rows of one network: n_splits random splits of the validation recordings into S (n_sel) and C (the rest)."""
    names = list(GRID_VARIANTS)
    rng = np.random.default_rng(seed)
    R = len(P["slices"])
    rows = []
    for sp in range(n_splits):
        perm = rng.permutation(R)
        sel = [P["slices"][r] for r in sorted(perm[:n_sel])]
        cal = [P["slices"][r] for r in sorted(perm[n_sel:])]
        for al in alphas:
            rows.append(dict(run=run, split=sp, n_cal=len(cal), n_sel=len(sel), **split_row(P, cal, sel, P["test_units"], al, names)))
    return rows


def identity_rows(P, run, alphas=ALPHAS):
    """The registered candidate calibrated on all recordings and evaluated on the test recordings (compared with the TN2 V3a rows)."""
    ft = frames_of(P["test_units"])
    out = []
    for al in alphas:
        k = calibrate(P, P["slices"], al, [REGISTERED])[REGISTERED]
        own, pfa = score(P, ft, k, REGISTERED)
        out.append(dict(run=run, alpha=al, own_loss=own, pfa_roi=pfa))
    return out


def check_identity(ident, registered):
    """Compare with the V3a record-tier rows of the last-epoch TN2 run; returns the number of rows compared."""
    ref = {(r["run"], round(float(r["alpha"]), 6)): r for r in registered if r["tier"] == "record" and r["variant"] == "V3a" and r["split"] == "0"}
    n = 0
    for r in ident:
        key = (r["run"], round(r["alpha"], 6))
        if key not in ref:
            raise SystemExit(f"identity check: no registered row for {key}")
        for mine in ("own_loss", "pfa_roi"):
            if abs(float(ref[key][mine]) - r[mine]) > 1e-9:
                raise SystemExit(f"identity check failed for {key}, {mine}: {ref[key][mine]} against {r[mine]}")
        n += 1
    if n == 0:
        raise SystemExit("identity check: nothing to compare")
    return n


def summarise(rows):
    """Mean over networks and splits per alpha, the share of splits in which the registered candidate is chosen, and the paired PFA difference."""
    out = []
    for al in sorted({r["alpha"] for r in rows}):
        rs = [r for r in rows if r["alpha"] == al]
        d = dict(alpha=al, rows=len(rs), constraint_met=float(np.mean([r["constraint_met"] for r in rs])),
                 share_registered_chosen=float(np.mean([r["chosen"] == REGISTERED for r in rs])))
        for k in ("chosen_own_ratio_pooled", "chosen_own_ratio_rec", "chosen_pfa", "chosen_pm_roi", "registered_own_ratio_pooled",
                  "registered_own_ratio_rec", "registered_pfa", "chosen_registered_loss_ratio"):
            d[k] = float(np.mean([r[k] for r in rs]))
        d["pfa_chosen_minus_registered"] = d["chosen_pfa"] - d["registered_pfa"]
        d["chosen_rec_ratio_max_over_networks"] = float(max(np.mean([r["chosen_own_ratio_rec"] for r in rs if r["run"] == run]) for run in {r["run"] for r in rs}))
        d["chosen_rec_over_1_share"] = float(np.mean([r["chosen_own_ratio_rec"] > 1 + 1e-12 for r in rs]))
        out.append(d)
    return out


def work(args):
    run, = args
    t0 = time.time()
    use_grid_variants()
    P = RR.concat_parts(T.prep_run(run, {}, part="val"), T.prep_run(run, {}, part="test"))
    rows, ident = network_rows(P, run), identity_rows(P, run)
    print(f"{run}: {len(P['ids'])} frames, {time.time() - t0:.0f} s", flush=True)
    return rows, ident


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--registered_rows", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True); ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r,) for r in a.runs]))
    rows = [r for rr, _ in res for r in rr]
    ident = [r for _, i in res for r in i]
    print("identity check passed for", check_identity(ident, list(csv.DictReader(open(a.registered_rows)))), "rows", flush=True)
    RR.write_new(f"{a.out}/selection_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/selection_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
