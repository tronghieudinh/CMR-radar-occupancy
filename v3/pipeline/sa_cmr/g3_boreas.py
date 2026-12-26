"""Baseline group G3 (shift adaptation) on Boreas sequences, driven from stored logits.

Purpose : compare, on one time-ordered drive, the threshold policies of design v3 section 3.2 group G3:
          static (gamma_nom), always_fb (gamma_fb at rho_safe in a fixed grid), trigger_entropy (entropy-only Mode 2),
          trigger_Dt (multi-feature Mode 2), aci_clipped(Delta), aci_unclipped(Delta) (Theorem 3), oracle (CRC on the
          drive's own frames, in-sample).
Input   : calibration logits/labels (frames of nominal drives, blocks of 40 frames as units) and a stream (one drive,
          time ordered); both as <run>/<part>_{logits,labels}.npy + frame_ids; options alpha, eta, delays, rho_safe.
Output  : one row per (method, delay): mean loss over valid and over clean frames, ratio to alpha, bound of Theorem 3,
          P_FA, share of frames in fallback, threshold at the end. CSV, never overwritten.
Run     : python g3_boreas.py --cal_run RUN --cal_part val --stream_run RUN --stream_part test --out FILE
Rules   : this file never reads a split by itself: the caller names the parts; the test parts of the weather drives are
          used only after the design is frozen (they are the TN4 measurement).
Model   : frame loss = beta-safe loss (V3a weights, r_max 50 m, r0 25 m, k_edge 2, mu 0.5, beta 0.5, c_min 2) on a fixed
          400-point logit grid; frames without occupied ROI cells are invalid (no feedback) and count 0 in the units.
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "plan"))
import sa_cmr_core as C  # noqa: E402

ROWS, COLS, ROI_M, NEAR_M = 128, 224, 50.0, 15.0
RANGE_M = (np.arange(ROWS) + 0.5) * ROI_M / ROWS
ROW_RANGE = np.repeat(RANGE_M[:, None], COLS, axis=1)
GRID = np.concatenate(([-np.inf], np.linspace(-20.0, 20.0, 400)))     # grid_size 400 (config), fixed offline
KF = len(GRID) - 1                                                    # finite grid points
INF_COL = KF + 1                                                      # extended column for gamma = +inf
WEIGHTS = dict(r_max=50.0, r0=25.0, k_edge=2, mu=0.5, beta=0.5, c_min=2)
GRID_SIZE_DEFAULT = 400


def set_grid(size):
    """Set the fixed offline candidate grid to `size` finite points between -20 and 20 (TN6 sensitivity); module globals follow."""
    global GRID, KF, INF_COL
    GRID = np.concatenate(([-np.inf], np.linspace(-20.0, 20.0, size)))
    KF = len(GRID) - 1
    INF_COL = KF + 1


# TN6 online sensitivity: one parameter at a time around the registered centre (eta 0.02, delta_trig 0.05, K_hold 40, grid 400)
TN6_CENTRE = dict(eta=0.02, delta_trig=0.05, k_hold=40, grid_size=400)
TN6_VALUES = dict(eta=[0.01, 0.05], delta_trig=[0.01, 0.10], k_hold=[10, 80], grid_size=[1600, 6400])


def tn6_settings():
    """[(name, parameter dict)]: the centre and each single-parameter variation of the registered sweep."""
    out = [("centre", dict(TN6_CENTRE))]
    for k, vals in TN6_VALUES.items():
        out += [(f"{k}={v}", dict(TN6_CENTRE, **{k: v})) for v in vals]
    return out
BLOCK = 40


def frame_arrays(s, y):
    """Per-frame outputs used by every Boreas driver: loss curve, false-alarm curve, shift features, near occupied ratio, validity."""
    near = (RANGE_M <= NEAR_M)[:, None]
    w, ok = C.compute_beta_safe_weights(y, ROW_RANGE, **WEIGHTS)
    loss, fa = np.zeros(KF + 2), np.zeros(KF + 2)
    loss[:KF + 1] = C.frame_safe_loss_curve(s, w, GRID)
    loss[INF_COL] = 1.0 if ok else 0.0
    sf = np.sort(s[y == 0])
    fa[:KF + 1] = 1 - np.searchsorted(sf, GRID, "left") / sf.size if sf.size else 0.0
    p = 1.0 / (1.0 + np.exp(-s))
    return loss, fa, C.UnsupervisedShiftTrigger.extract_features(p, s), float((y[near[:, 0]] > 0).mean()), ok


def _chunk(args):
    run, part, lo, hi = args
    lg = np.load(f"{run}/{part}_logits.npy", mmap_mode="r")
    lb = np.load(f"{run}/{part}_labels.npy", mmap_mode="r")
    n = hi - lo
    loss, fa = np.zeros((n, KF + 2)), np.zeros((n, KF + 2))
    feats, ratio, valid = np.zeros((n, 4)), np.zeros(n), np.zeros(n, bool)
    for j, i in enumerate(range(lo, hi)):
        loss[j], fa[j], feats[j], ratio[j], valid[j] = frame_arrays(np.asarray(lg[i], dtype=np.float64), np.asarray(lb[i]))
    return loss, fa, feats, ratio, valid


def prep_stream(run, part, jobs=1):
    """Per-frame arrays of one stored part, computed in parallel over frame chunks."""
    N = np.load(f"{run}/{part}_logits.npy", mmap_mode="r").shape[0]
    ids = [l.strip() for l in open(f"{run}/frame_ids_{part}.txt") if l.strip()]
    edges = np.linspace(0, N, max(1, min(jobs, N)) + 1).astype(int)
    work = [(run, part, int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            parts = list(ex.map(_chunk, work))
    else:
        parts = [_chunk(w) for w in work]
    loss, fa, feats, ratio, valid = (np.concatenate([p[i] for p in parts]) for i in range(5))
    return dict(ids=ids, loss=loss, fa=fa, feats=feats, ratio=ratio, valid=valid)


def drive_of(fid):
    return "-".join(fid.split("_")[0].split("-")[:-1])


def keep_drive(S, drive):
    """Frames of one drive (frame-id prefix) from a prepared stream."""
    m = np.array([drive_of(i) == drive for i in S["ids"]])
    return {k: (v[m] if isinstance(v, np.ndarray) else [x for x, f in zip(v, m) if f]) for k, v in S.items()}


def block_units(S, drive_slices=None):
    """Mean loss curves of contiguous blocks of 40 frames (drops a shorter last block)."""
    n = S["loss"].shape[0]
    return np.stack([S["loss"][a:a + BLOCK, :KF + 1].mean(0) for a in range(0, n - BLOCK + 1, BLOCK)])


def idx_of_gamma(g):
    return 0 if not np.isfinite(g) and g < 0 else (INF_COL if np.isposinf(g) else int(np.searchsorted(GRID, g)))


def aci_curves(L, valid, ok, alpha, eta, delay, k_init, clip=False):
    """Delayed counterfactual ACI on per-frame loss curves L (columns: -inf, finite grid, +inf). Returns the index sequence."""
    q = C._warm_start_q(GRID[k_init] if k_init <= KF else np.inf, GRID[1:])
    buf, out = [], np.zeros(L.shape[0], int)
    for t in range(L.shape[0]):
        k = 0 if q <= 0 else (INF_COL if q >= 1 else 1 + min(int(np.floor(q * KF)), KF - 1))
        out[t] = k
        buf.append((valid[t] and ok[t], L[t, k]))
        if len(buf) > delay:
            use, l = buf.pop(0)
            if use:
                q += eta * (alpha - l)
                if clip:
                    q = min(1.0, max(0.0, q))
    return out


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def run_methods(cal, stream, alpha, eta=0.02, delays=(0, 1, 10, 40), rho_grid=(1.5, 2.0, 2.5, 3.0), delta_trig=0.05, k_hold=40):
    """rho_safe is not tuned on any weather drive: the grid is fixed in advance and every value is reported."""
    units = cal["units"] if "units" in cal else block_units(cal)      # precomputed units: blocks cut inside each drive
    k_nom = idx_of_gamma(C.crc_select_threshold(units, GRID, alpha))
    gate = C.SensorHealthGate.fit(cal["ratio"][cal["valid"]])
    ok = (stream["ratio"] >= gate.low_ratio) & (stream["ratio"] <= gate.high_ratio)
    N = stream["loss"].shape[0]
    seqs, rho_of = {"static": np.full(N, k_nom)}, {}
    active = {}
    for name, cols in (("trigger_entropy", [0]), ("trigger_Dt", [0, 1, 2, 3])):
        trig = C.UnsupervisedShiftTrigger.fit(cal["feats"][:, cols], delta_trig=delta_trig, k_hold=k_hold, cross_fit=True)
        active[name] = np.array([trig.update(f[cols])[0] for f in stream["feats"]])
    for rho in rho_grid:
        k_fb = idx_of_gamma(C.crc_select_threshold(units, GRID, alpha / rho))
        seqs[f"always_fb_rho{rho}"] = np.full(N, k_fb)
        for name, act in active.items():
            seqs[f"{name}_rho{rho}"] = np.where(act, np.minimum(k_nom, k_fb), k_nom)
        rho_of.update({f"always_fb_rho{rho}": rho, f"trigger_entropy_rho{rho}": rho, f"trigger_Dt_rho{rho}": rho})
    seqs["oracle"] = np.full(N, idx_of_gamma(C.crc_select_threshold(block_units(stream), GRID, alpha)))
    for d in delays:
        seqs[f"aci_unclipped_d{d}"] = aci_curves(stream["loss"], stream["valid"], ok, alpha, eta, d, k_nom, False)
        seqs[f"aci_clipped_d{d}"] = aci_curves(stream["loss"], stream["valid"], ok, alpha, eta, d, k_nom, True)
    rows = []
    t = np.arange(N)
    for name, k in seqs.items():
        loss_t, fa_t = stream["loss"][t, k], stream["fa"][t, k]
        v, clean = stream["valid"], stream["valid"] & ok
        act = next((active[n] for n in active if name.startswith(n)), None)
        row = dict(method=name, alpha=alpha, rho_safe=rho_of.get(name, ""), n_frames=N, n_valid=int(v.sum()), n_clean=int(clean.sum()),
                   loss_valid=float(loss_t[v].mean()) if v.any() else np.nan,
                   loss_clean=float(loss_t[clean].mean()) if clean.any() else np.nan,
                   ratio_clean=float(loss_t[clean].mean() / alpha) if clean.any() else np.nan,
                   pfa=float(fa_t.mean()),
                   frac_fallback=float(act.mean()) if act is not None else (1.0 if name.startswith("always_fb") else 0.0),
                   deg_rate=float((k == 0).mean()), max_deg_run=int(longest_run(k == 0)),     # share of frames with gamma = -inf, longest such run
                   final_threshold=float(GRID[min(k[-1], KF)]) if k[-1] <= KF else float("inf"))
        if name.startswith("aci_unclipped") and clean.any():
            d = int(name.split("_d")[1]); Nn = int(clean.sum())
            row["bound_upper"] = alpha + 1 / (eta * Nn) + (d + 1) * (1 - alpha) / Nn
            row["within_bound"] = int(row["loss_clean"] <= row["bound_upper"] + 1e-12)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal_run", required=True); ap.add_argument("--cal_part", default="val")
    ap.add_argument("--stream_run", required=True); ap.add_argument("--stream_part", default="val")
    ap.add_argument("--drive", help="keep only the frames of this drive from the stream (frame-id prefix)")
    ap.add_argument("--cal_drive", help="keep only the frames of this drive from the calibration part")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.04, 0.08, 0.12])
    ap.add_argument("--eta", type=float, default=0.02)
    ap.add_argument("--grid_size", type=int, default=GRID_SIZE_DEFAULT)
    ap.add_argument("--tn6", action="store_true", help="run the registered one-at-a-time sensitivity sweep (eta, delta_trig, K_hold, grid size)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"output exists: {a.out}")
    rows, prepared = [], {}
    for name, prm in (tn6_settings() if a.tn6 else [("centre", dict(TN6_CENTRE, eta=a.eta, grid_size=a.grid_size))]):
        set_grid(prm["grid_size"])
        if prm["grid_size"] not in prepared:                 # the loss curves depend on the grid; other parameters reuse them
            cal = prep_stream(a.cal_run, a.cal_part, a.jobs)
            stream = prep_stream(a.stream_run, a.stream_part, a.jobs)
            if a.drive:
                stream = keep_drive(stream, a.drive)
            if a.cal_drive:
                cal = keep_drive(cal, a.cal_drive)
            prepared[prm["grid_size"]] = (cal, stream)
        cal, stream = prepared[prm["grid_size"]]
        for al in a.alphas:
            rows += [dict(r, setting=name) for r in run_methods(cal, stream, al, prm["eta"], delta_trig=prm["delta_trig"], k_hold=prm["k_hold"])]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows to {a.out}; unclipped bound violations: {sum(1 for r in rows if r.get('within_bound') == 0)}")


if __name__ == "__main__":
    main()
