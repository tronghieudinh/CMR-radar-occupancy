"""Gap g of the sub-block tier chosen on the selection recordings of the three-way split (addendum B46, RADIal).

Purpose : the registered gap came from the within-recording autocorrelation of the frame loss on the validation recordings that also
          calibrate. For the networks of addendum B42 the autocorrelation is measured on the selection recordings (part "sel" of the
          folders written by split_selection_exports.py), with the functions of acf_by_recording.py, and g is chosen by the registered
          rule: the smallest lag at which the mean over the networks is at most 0.10 for alpha 0.04 and 0.08. A sensitivity rule demands
          this at every lag from g to 30. A bootstrap over the selection recordings shows how well g is determined. The sub-block
          tier is then evaluated on the test recordings at the chosen g, at 15, and at 10.
Identity: (a) the autocorrelation function run on part "val" of the registered networks must reproduce acf_within_val_*_b17.csv to the four
          decimals of that file (--identity_runs, --identity_csv); (b) with --b42_tn2_rows, the sub-block rows at g = 15 and alpha 0.04 must
          equal the sub15 V3a rows of the registered evaluation of the same networks (1e-9). A failure stops the run.
Input   : --runs (B42 view folders with val, sel, test parts), --out, --freeze_tag; optional identity inputs.
Output  : gap_acf_<ts>.csv, gap_choice_<ts>.csv, gap_eval_rows_<ts>.csv, gap_eval_summary_<ts>.csv in --out.
Run     : python addendum_radial_gap_selection.py --runs RUN [RUN ...] --out DIR --freeze_tag TAG [--identity_runs R ... --identity_csv CSV]
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "audit"))
import acf_by_recording as AC  # noqa: E402

import addendum_radial_robustness as RB  # noqa: E402
import registered_radial as RR  # noqa: E402

ALPHAS = (0.04, 0.08)
THRESHOLD = 0.10
SENS_MAXLAG = 30
DR = 103.0 / 256
N_BOOT, SEED = 1000, 2026


def run_acf(run, part, alphas=ALPHAS, dr=DR, rmax=50.0, grid_size=800):
    """Per alpha: (within-recording ACF array over lags 0..MAXLAG, pair counts, frame loss at the CRC threshold, recording segments)."""
    lg = np.load(f"{run}/{part}_logits.npy", mmap_mode="r")
    lb = np.load(f"{run}/{part}_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{run}/frame_ids_{part}.txt") if l.strip()]
    mask = (np.arange(lg.shape[1]) + 0.5) * dr <= rmax
    occ = np.concatenate([np.asarray(lg[i])[mask][np.asarray(lb[i])[mask] > 0] for i in range(0, lg.shape[0], 7)])
    grid = np.quantile(occ, np.linspace(0, 1, grid_size))
    curves = AC.frame_losses(lg, lb, mask, grid)
    segs = AC.segments(ids)
    out = {}
    for al in alphas:
        loss = curves[:, AC.crc_index(curves, al)]
        _, w, cnt = AC.acf(loss, segs)
        out[al] = (w, cnt, loss, segs)
    return out


def first_crossing(acf_by_alpha, threshold=THRESHOLD):
    """Smallest lag >= 1 at which the ACF is at most `threshold` for every alpha (arrays indexed by lag); None if there is none."""
    n = min(len(a) for a in acf_by_alpha.values())
    for lag in range(1, n):
        if all(a[lag] <= threshold for a in acf_by_alpha.values()):
            return lag
    return None


def sustained_crossing(acf_by_alpha, threshold=THRESHOLD, maxlag=SENS_MAXLAG):
    """Smallest g >= 1 such that the ACF is at most `threshold` for every alpha at every lag from g to `maxlag`; None if there is none."""
    ok = [all(a[lag] <= threshold for a in acf_by_alpha.values()) for lag in range(0, maxlag + 1)]
    for g in range(1, maxlag + 1):
        if all(ok[g:]):
            return g
    return None


def mean_acf(per_net, alphas=ALPHAS):
    """{alpha: ACF averaged over the networks}; per_net is a list of run_acf results."""
    return {al: np.mean([n[al][0] for n in per_net], axis=0) for al in alphas}


def bootstrap_g(per_net, n_boot=N_BOOT, seed=SEED, alphas=ALPHAS):
    """g (registered rule) for each resample of the recordings, the same resample for every network; the CRC thresholds stay fixed."""
    rng = np.random.default_rng(seed)
    n_rec = len(per_net[0][alphas[0]][3])
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_rec, n_rec)
        acfs = {}
        for al in alphas:
            segs = per_net[0][al][3]
            res = [AC.acf(n[al][2], [segs[j] for j in pick])[1] for n in per_net]
            acfs[al] = np.mean(res, axis=0)
        out.append(first_crossing(acfs))
    return out


def quantiles(gs, qs=(5, 50, 95)):
    """Percentiles of the resampled g, ignoring resamples without a crossing (their number is returned as well)."""
    ok = np.array([g for g in gs if g is not None], float)
    return {f"q{q}": float(np.percentile(ok, q)) if ok.size else float("nan") for q in qs}, len(gs) - ok.size


def check_acf_identity(rows, csv_path, atol=5e-5):
    """`rows` = dicts (run, alpha, lag, acf_within) computed on part val; compare with the archived file at its four decimals."""
    ref = {(r["run"], round(float(r["alpha"]), 6), int(r["lag"])): float(r["acf_within"]) for r in csv.DictReader(open(csv_path))}
    n = 0
    for r in rows:
        key = (r["run"], round(float(r["alpha"]), 6), int(r["lag"]))
        if key not in ref:
            raise SystemExit(f"identity check: no archived row for {key}")
        if abs(ref[key] - r["acf_within"]) > atol:
            raise SystemExit(f"identity check failed for {key}: {ref[key]} against {r['acf_within']}")
        n += 1
    if n == 0:
        raise SystemExit("identity check: nothing to compare")
    return n


def acf_rows(run, part, res):
    return [dict(run=run, part=part, alpha=al, lag=lag, acf_within=round(float(w[lag]), 4), n_pairs=int(cnt[lag]))
            for al, (w, cnt, _, _) in res.items() for lag in range(len(w))]


def eval_rows(run, gaps, alphas=ALPHAS):
    P = RB.load_P(run, ["V3a"])
    return RB.gap_rows(P, run, gaps=gaps, alphas=alphas)


def summarise(rows):
    out = []
    for g in sorted({r["gap"] for r in rows}):
        for al in sorted({r["alpha"] for r in rows}):
            rs = [r for r in rows if r["gap"] == g and r["alpha"] == al]
            out.append(dict(gap=g, alpha=al, networks=len(rs), n_units=float(np.mean([r["n_units"] for r in rs])),
                            feasible=float(np.mean([r["feasible"] for r in rs])), own_ratio_rec=float(np.mean([r["own_ratio_rec"] for r in rs])),
                            own_rec_max_network=float(max(r["own_ratio_rec"] for r in rs)), own_rec_networks_over_1=int(sum(r["own_ratio_rec"] > 1 for r in rs)),
                            pm_ratio=float(np.mean([r["pm_ratio"] for r in rs])), pfa=float(np.mean([r["pfa"] for r in rs]))))
    return out


def check_b42_identity(rows, tn2_path):
    """The g = 15, alpha 0.04 rows against the sub15 V3a rows of the registered evaluation (own loss and PFA of the pooled test frames)."""
    reg = {r["run"]: r for r in csv.DictReader(open(tn2_path)) if r["tier"] == "sub15" and r["variant"] == "V3a" and r["split"] == "0"
           and abs(float(r["alpha"]) - 0.04) < 1e-9 and r["alpha_veh"] in ("", None)}
    n = 0
    for r in rows:
        if r["gap"] != 15 or abs(r["alpha"] - 0.04) > 1e-9:
            continue
        ref = reg[r["run"]]
        for mine, theirs, scale in (("own_ratio_pooled", "own_loss", 0.04), ("pfa", "pfa_roi", 1.0)):
            if abs(r[mine] * scale - float(ref[theirs])) > 1e-9:
                raise SystemExit(f"B42 identity failed for {r['run']} {mine}: {r[mine] * scale} against {ref[theirs]}")
        n += 1
    return n


def acf_work(args):
    run, = args
    return run, run_acf(run, "sel"), run_acf(run, "val")


def identity_work(args):
    run, = args
    return acf_rows(run, "val", run_acf(run, "val"))


def eval_work(args):
    run, gaps = args
    return eval_rows(run, gaps)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--identity_runs", nargs="*", default=[]); ap.add_argument("--identity_csv", default=None)
    ap.add_argument("--b42_tn2_rows", default=None); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        if a.identity_runs:
            ident = [r for rr in ex.map(identity_work, [(r,) for r in a.identity_runs]) for r in rr]
            print("ACF identity check passed for", check_acf_identity(ident, a.identity_csv), "rows", flush=True)
        res = list(ex.map(acf_work, [(r,) for r in a.runs]))
    sel = [r[1] for r in res]; cal = [r[2] for r in res]
    acf_all = [r for run, s, c in res for r in acf_rows(run, "sel", s) + acf_rows(run, "val", c)]
    g_main, g_sens = first_crossing(mean_acf(sel)), sustained_crossing(mean_acf(sel))
    g_cal, g_cal_sens = first_crossing(mean_acf(cal)), sustained_crossing(mean_acf(cal))
    boot = bootstrap_g(sel)
    q, n_none = quantiles(boot)
    choice = [dict(g_sel_main=g_main, g_sel_sustained=g_sens, g_cal18_main=g_cal, g_cal18_sustained=g_cal_sens, boot_n=len(boot), boot_none=n_none, **q)]
    print("g chosen:", choice[0], flush=True)
    gaps = sorted({g for g in (g_main, g_sens, g_cal, 15, 10) if g is not None})
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        rows = [r for rr in ex.map(eval_work, [(r, gaps) for r in a.runs]) for r in rr]
    if a.b42_tn2_rows:
        print("B42 identity check passed for", check_b42_identity(rows, a.b42_tn2_rows), "rows", flush=True)
    RR.write_new(f"{a.out}/gap_acf_{ts}.csv", acf_all)
    RR.write_new(f"{a.out}/gap_choice_{ts}.csv", choice)
    RR.write_new(f"{a.out}/gap_eval_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/gap_eval_summary_{ts}.csv", summarise(rows))
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
