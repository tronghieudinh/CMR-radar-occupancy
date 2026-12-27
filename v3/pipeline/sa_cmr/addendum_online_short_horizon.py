"""Short-horizon behavior of the online rule and coverage of the sensor-health gate on the weather drives (addendum B29).

Purpose : Proposition 3 holds for every horizon T but is weak when T is short, and the gate decides which frames count. This script replays
          the registered weather streams (calibration on the 15 clear extra drives, alpha = 0.08) with two policies, the static threshold
          and delayed online control without clipping (eta 0.02, delay 40), and reports
          (i) prefix averages: the mean loss over the clean frames of the first w frames, with the bound of Proposition 3 for that count;
          (ii) rolling averages: the distribution over time of the mean loss over every window of w frames (no bound is claimed);
          (iii) gate coverage: share of frames with an open gate, the longest closed run, and loss and PFA on open and closed frames.
          w = 120, 600, 1200, 2400 frames, that is 1, 5, 10, 20 minutes at 2 Hz.
Identity: the whole-stream mean loss over alpha of both policies equals the registered g3 rows (pool clear_15, alpha 0.08) to 1e-9.
Input   : --export_roots (as registered_boreas_tn4.py), --registered_g3_rows, --out, --freeze_tag; optional --stride, --jobs, --seeds.
Output  : short_horizon_prefix_<ts>.csv, short_horizon_rolling_<ts>.csv, gate_coverage_<ts>.csv (one row per seed, drive, policy, window).
Run     : python addendum_online_short_horizon.py --export_roots R1 R2 ... --registered_g3_rows CSV --out DIR --freeze_tag TAG
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import g3_boreas as G
import registered_boreas_tn4 as T4
import registered_radial as RR
import sa_cmr_core as C

WINDOWS = (120, 600, 1200, 2400)            # frames: 1, 5, 10, 20 minutes at 2 Hz
ALPHA, ETA, DELAY = 0.08, 0.02, 40
POLICIES = ("static", "aci_unclipped_d40")


def sequences(cal, stream, alpha=ALPHA, eta=ETA, delay=DELAY):
    """Threshold index of every frame for the two policies, and the clean-frame mask (valid label and open gate), as in g3_boreas.run_methods."""
    units = cal["units"] if "units" in cal else G.block_units(cal)
    k_nom = G.idx_of_gamma(C.crc_select_threshold(units, G.GRID, alpha))
    gate = C.SensorHealthGate.fit(cal["ratio"][cal["valid"]])
    ok = (stream["ratio"] >= gate.low_ratio) & (stream["ratio"] <= gate.high_ratio)
    N = stream["loss"].shape[0]
    seqs = {"static": np.full(N, k_nom), "aci_unclipped_d40": G.aci_curves(stream["loss"], stream["valid"], ok, alpha, eta, delay, k_nom, False)}
    return seqs, ok


def prefix_rows(loss_t, clean, alpha, eta=ETA, delay=DELAY, windows=WINDOWS):
    """Mean loss over alpha of the clean frames among the first w frames, with the bound of Proposition 3 for that number of clean frames."""
    rows = []
    for w in windows:
        if w > len(loss_t):
            continue
        n = int(clean[:w].sum())
        if n == 0:
            continue
        mean = float(loss_t[:w][clean[:w]].mean())
        bound = alpha + 1.0 / (eta * n) + (delay + 1) * (1 - alpha) / n
        rows.append(dict(window=w, n_clean=n, ratio=mean / alpha, bound_ratio=bound / alpha, within_bound=int(mean <= bound + 1e-12)))
    return rows


def rolling_rows(loss_t, clean, alpha, windows=WINDOWS):
    """Distribution over time of the window mean loss over alpha (mean over the clean frames of each window of w frames)."""
    rows = []
    c = np.concatenate(([0.0], np.cumsum(np.where(clean, loss_t, 0.0))))
    m = np.concatenate(([0], np.cumsum(clean.astype(int))))
    for w in windows:
        if w > len(loss_t):
            continue
        num, den = c[w:] - c[:-w], m[w:] - m[:-w]
        ok = den > 0
        if not ok.any():
            continue
        r = num[ok] / den[ok] / alpha
        rows.append(dict(window=w, n_windows=int(ok.sum()), q50=float(np.quantile(r, 0.5)), q90=float(np.quantile(r, 0.9)), max=float(r.max()),
                         frac_above_1=float((r > 1.0).mean())))
    return rows


def gate_rows(loss_t, fa_t, valid, ok):
    """Gate coverage and the loss and PFA on frames with an open and a closed gate (loss over the valid frames of each group)."""
    closed = ~ok
    out = dict(n_frames=len(ok), open_share=float(ok.mean()), valid_share=float(valid.mean()), longest_closed_run=G.longest_run(closed),
               pfa_open=float(fa_t[ok].mean()) if ok.any() else np.nan, pfa_closed=float(fa_t[closed].mean()) if closed.any() else np.nan)
    for name, sel in (("open", valid & ok), ("closed", valid & closed)):
        out[f"loss_{name}"] = float(loss_t[sel].mean()) if sel.any() else np.nan
        out[f"n_valid_{name}"] = int(sel.sum())
    return out


def stream_rows(cal, stream, drive, cls, seed, alpha=ALPHA):
    """(prefix, rolling, gate, identity) rows of one weather stream and seed."""
    seqs, ok = sequences(cal, stream, alpha)
    clean = stream["valid"] & ok
    t = np.arange(len(ok))
    pre, rol, gat, ident = [], [], [], []
    for name in POLICIES:
        k = seqs[name]
        loss_t, fa_t = stream["loss"][t, k], stream["fa"][t, k]
        key = dict(seed=seed, drive=drive, weather_class=cls, method=name)
        pre += [dict(key, **r) for r in prefix_rows(loss_t, clean, alpha)]
        rol += [dict(key, **r) for r in rolling_rows(loss_t, clean, alpha)]
        gat.append(dict(key, **gate_rows(loss_t, fa_t, stream["valid"], ok)))
        ident.append(dict(key, ratio_clean=float(loss_t[clean].mean() / alpha) if clean.any() else np.nan))
    return pre, rol, gat, ident


def check_identity(ident, registered, alpha=ALPHA):
    """Whole-stream ratio_clean must equal the registered g3 rows (pool clear_15); returns the number of rows compared."""
    ref = {(r["drive"], int(r["seed"]), r["method"]): float(r["ratio_clean"]) for r in registered
           if r["pool"] == "clear_15" and abs(float(r["alpha"]) - alpha) < 1e-9 and r["method"] in POLICIES}
    n = 0
    for r in ident:
        key = (r["drive"], r["seed"], r["method"])
        if key not in ref:
            raise SystemExit(f"identity check: no registered row for {key}")
        if not (abs(ref[key] - r["ratio_clean"]) <= 1e-9 or (np.isnan(ref[key]) and np.isnan(r["ratio_clean"]))):
            raise SystemExit(f"identity check failed for {key}: {ref[key]} against {r['ratio_clean']}")
        n += 1
    if n == 0:
        raise SystemExit("identity check: nothing to compare")
    return n


def seed_task(args):
    roots, seed, stride, cfg = args
    t0 = time.time()
    clear, _, weather = T4.drive_lists(cfg)
    cal_curves = {d: T4.curves_task((roots, d, seed, stride))[2] for d in clear}
    cal = T4.assemble_cal(cal_curves, clear, stride)
    out = ([], [], [], [])
    for d, cls in weather.items():
        stream = T4.curves_task((roots, d, seed, 1))[2]
        for acc, rows in zip(out, stream_rows(cal, stream, d, cls, seed)):
            acc.extend(rows)
    print(f"seed {seed}: {time.time() - t0:.0f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export_roots", nargs="+", required=True); ap.add_argument("--registered_g3_rows", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--stride", type=int, default=4); ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=T4.SEEDS)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    cfg = os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(seed_task, [(a.export_roots, s, a.stride, cfg) for s in a.seeds]))
    pre, rol, gat, ident = ([r for rs in res for r in rs[i]] for i in range(4))
    print("identity check passed for", check_identity(ident, list(csv.DictReader(open(a.registered_g3_rows)))), "rows", flush=True)
    for name, rows in (("prefix", pre), ("rolling", rol), ("gate_coverage", gat)):
        RR.write_new(f"{a.out}/short_horizon_{name}_{ts}.csv" if name != "gate_coverage" else f"{a.out}/gate_coverage_{ts}.csv", rows)
    print(f"{len(pre)} prefix, {len(rol)} rolling, {len(gat)} gate rows written to {a.out}")


if __name__ == "__main__":
    main()
