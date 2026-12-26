"""Autocorrelation of the per-frame miss loss on the validation part (TN3 part B).

Purpose : measure how fast the frame-level loss decorrelates, with the mean removed globally and
          within each segment, to separate recording/drive effects from short-term correlation.
Input   : run folders with val_logits.npy, val_labels.npy, frame_ids_val.txt; --range_m per row
          (row i is at (i+0.5)*dr), --rmax region of interest, --alphas.
Output  : CSV rows (run, alpha, lag, acf_global, acf_within, n_pairs). Validation data only.
Run     : python acf_by_recording.py --runs RUN [RUN ...] --dr 0.402 --rmax 50 --alphas 0.04 0.08 --out acf.csv
Method  : frame loss = fraction of occupied ROI cells with logit < gamma; gamma = frame-level CRC
          threshold (largest grid value with (sum loss + 1)/(n + 1) <= alpha); segments = consecutive
          frames of one recording (RADIal) or without a time gap > 1 s (Boreas, 2 Hz).
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

MAXLAG = 60


def frame_losses(logits, labels, rows_mask, grid):
    """Per-frame miss curves, shape (N, len(grid)); frames without occupied ROI cells get 0."""
    out = np.zeros((logits.shape[0], len(grid)))
    for i in range(logits.shape[0]):
        s = np.asarray(logits[i])[rows_mask][np.asarray(labels[i])[rows_mask] > 0]
        if s.size:
            out[i] = np.searchsorted(np.sort(s), grid, side="left") / s.size
    return out


def crc_index(curves, alpha):
    n = curves.shape[0]
    ok = np.where((curves.sum(0) + 1) / (n + 1) <= alpha)[0]
    return int(ok[-1]) if ok.size else 0


def segments(ids):
    """Start/end index pairs of segments: same recording, or Boreas frames at most 1 s apart."""
    out, start = [], 0
    for i in range(1, len(ids) + 1):
        cut = i == len(ids)
        if not cut:
            a, b = ids[i - 1], ids[i]
            if "@" in a or "@" in b:
                cut = a.split("@")[1].rsplit("_", 1)[0] != b.split("@")[1].rsplit("_", 1)[0]
            else:
                cut = (int(b.rsplit("_", 1)[1]) - int(a.rsplit("_", 1)[1])) / 1e6 > 1.0
        if cut:
            out.append((start, i))
            start = i
    return out


def acf(loss, segs, maxlag=MAXLAG):
    """Pooled autocorrelation with the global mean and with the per-segment mean removed."""
    m = loss.mean()
    g_num, w_num = np.zeros(maxlag + 1), np.zeros(maxlag + 1)
    cnt = np.zeros(maxlag + 1)
    for a, b in segs:
        x = loss[a:b]
        xg, xw = x - m, x - x.mean()
        for lag in range(0, min(maxlag, len(x) - 1) + 1):
            g_num[lag] += (xg[:len(x) - lag] * xg[lag:]).sum()
            w_num[lag] += (xw[:len(x) - lag] * xw[lag:]).sum()
            cnt[lag] += len(x) - lag
    g = (g_num / np.maximum(cnt, 1))
    w = (w_num / np.maximum(cnt, 1))
    return (g / g[0] if g[0] > 0 else g), (w / w[0] if w[0] > 0 else w), cnt


def one_run(args):
    """ACF rows of one run folder (unit of parallel work)."""
    run, dr, rmax, alphas, grid_size = args
    lg = np.load(f"{run}/val_logits.npy", mmap_mode="r")
    lb = np.load(f"{run}/val_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{run}/frame_ids_val.txt") if l.strip()]
    mask = (np.arange(lg.shape[1]) + 0.5) * dr <= rmax
    occ = np.concatenate([np.asarray(lg[i])[mask][np.asarray(lb[i])[mask] > 0] for i in range(0, lg.shape[0], 7)])
    grid = np.quantile(occ, np.linspace(0, 1, grid_size))
    curves = frame_losses(lg, lb, mask, grid)
    segs = segments(ids)
    rows = []
    for al in alphas:
        k = crc_index(curves, al)
        g, w, cnt = acf(curves[:, k], segs)
        for lag in range(MAXLAG + 1):
            rows.append(dict(run=run, alpha=al, lag=lag, acf_global=round(float(g[lag]), 4),
                             acf_within=round(float(w[lag]), 4), n_pairs=int(cnt[lag]),
                             mean_loss=round(float(curves[:, k].mean()), 4), n_segments=len(segs)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--dr", type=float, required=True)
    ap.add_argument("--rmax", type=float, default=50.0)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.04, 0.08])
    ap.add_argument("--grid_size", type=int, default=800)
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes, one run folder each")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"output exists: {a.out}")
    work = [(r, a.dr, a.rmax, a.alphas, a.grid_size) for r in a.runs]
    if a.jobs > 1 and len(work) > 1:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            parts = list(ex.map(one_run, work))
    else:
        parts = [one_run(w) for w in work]
    rows = [r for part in parts for r in part]
    with open(a.out, "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)
    print(len(a.runs), "runs written to", a.out)


if __name__ == "__main__":
    main()
