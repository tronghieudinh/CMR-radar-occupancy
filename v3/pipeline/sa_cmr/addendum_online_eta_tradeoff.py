"""Step-size trade-off of delayed online control on the weather streams (addendum B35c).

Purpose : the main text reports one step size (eta 0.02). This script replays the 15 weather streams (five seeds, calibration on the 15 clear
          drives, alpha 0.08, delay 40, no clipping) with eta in {0.005, 0.01, 0.02, 0.05, 0.1} and reports, per drive and seed, the loss over
          alpha on the clean frames, PFA, and the share of frames at threshold -inf (degradation); the static threshold is added for reference.
Identity: eta 0.02 and the static threshold reproduce the registered g3 rows (ratio_clean and pfa, 1e-9).
Input   : --export_roots (as registered_boreas_tn4.py), --registered_g3_rows, --out, --freeze_tag; optional --stride, --jobs, --seeds.
Output  : eta_rows_<ts>.csv (one row per seed, drive, setting) and eta_summary_<ts>.csv (mean over drives of the mean over seeds, per setting).
Run     : python addendum_online_eta_tradeoff.py --export_roots R1 R2 ... --registered_g3_rows CSV --out DIR --freeze_tag TAG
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

ETAS = (0.005, 0.01, 0.02, 0.05, 0.1)
ALPHA, DELAY = 0.08, 40


def eta_rows(cal, stream, drive, cls, seed, alpha=ALPHA, etas=ETAS, delay=DELAY):
    """Rows of one weather stream: the static threshold and the unclipped online rule for each step size."""
    units = cal["units"] if "units" in cal else G.block_units(cal)
    k_nom = G.idx_of_gamma(C.crc_select_threshold(units, G.GRID, alpha))
    gate = C.SensorHealthGate.fit(cal["ratio"][cal["valid"]])
    ok = (stream["ratio"] >= gate.low_ratio) & (stream["ratio"] <= gate.high_ratio)
    clean = stream["valid"] & ok
    N = stream["loss"].shape[0]
    t = np.arange(N)
    settings = {"static": np.full(N, k_nom)}
    for eta in etas:
        settings[f"eta_{eta}"] = G.aci_curves(stream["loss"], stream["valid"], ok, alpha, eta, delay, k_nom, False)
    rows = []
    for name, k in settings.items():
        loss_t, fa_t = stream["loss"][t, k], stream["fa"][t, k]
        rows.append(dict(seed=seed, drive=drive, weather_class=cls, setting=name, eta=name.split("_")[1] if name != "static" else "",
                         ratio_clean=float(loss_t[clean].mean() / alpha) if clean.any() else float("nan"), pfa=float(fa_t.mean()),
                         deg_rate=float((k == 0).mean()), n_clean=int(clean.sum())))
    return rows


def check_identity(rows, registered, alpha=ALPHA):
    """eta 0.02 and static must equal the registered g3 rows (pool clear_15); returns the number of rows compared."""
    names = {"static": "static", "eta_0.02": "aci_unclipped_d40"}
    ref = {(r["drive"], int(r["seed"]), r["method"]): r for r in registered
           if r["pool"] == "clear_15" and abs(float(r["alpha"]) - alpha) < 1e-9 and r["method"] in names.values()}
    n = 0
    for r in rows:
        if r["setting"] not in names:
            continue
        key = (r["drive"], r["seed"], names[r["setting"]])
        if key not in ref:
            raise SystemExit(f"identity check: no registered row for {key}")
        for mine, theirs in (("ratio_clean", "ratio_clean"), ("pfa", "pfa")):
            a, b = float(ref[key][theirs]), r[mine]
            if not (abs(a - b) <= 1e-9 or (np.isnan(a) and np.isnan(b))):
                raise SystemExit(f"identity check failed for {key}, {mine}: {a} against {b}")
        n += 1
    if n == 0:
        raise SystemExit("identity check: nothing to compare")
    return n


def summarise(rows):
    """Mean over drives of the per-drive mean over seeds, and the share of drives with loss over alpha above one."""
    out = []
    for setting in dict.fromkeys(r["setting"] for r in rows):
        by_drive = {}
        for r in rows:
            if r["setting"] == setting:
                by_drive.setdefault(r["drive"], []).append(r)
        d = dict(setting=setting, eta=by_drive[next(iter(by_drive))][0]["eta"], drives=len(by_drive))
        for c in ("ratio_clean", "pfa", "deg_rate"):
            per = [np.nanmean([x[c] for x in rs]) for rs in by_drive.values()]
            d[c] = float(np.mean(per))
        d["median_ratio_clean"] = float(np.median([np.nanmean([x["ratio_clean"] for x in rs]) for rs in by_drive.values()]))
        out.append(d)
    return out


def seed_task(args):
    roots, seed, stride, cfg = args
    t0 = time.time()
    clear, _, weather = T4.drive_lists(cfg)
    cal = T4.assemble_cal({d: T4.curves_task((roots, d, seed, stride))[2] for d in clear}, clear, stride)
    rows = []
    for d, cls in weather.items():
        rows += eta_rows(cal, T4.curves_task((roots, d, seed, 1))[2], d, cls, seed)
    print(f"seed {seed}: {time.time() - t0:.0f} s", flush=True)
    return rows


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
    rows = [r for rr in res for r in rr]
    print("identity check passed for", check_identity(rows, list(csv.DictReader(open(a.registered_g3_rows)))), "rows", flush=True)
    RR.write_new(f"{a.out}/eta_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/eta_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
