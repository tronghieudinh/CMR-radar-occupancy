"""Compare two exports of the same logits (for example CPU versus GPU) file by file.

Purpose : quantify the numerical difference between two exports so that a mixed-device data set can be documented.
Input   : two export directories with the layout <sequence>/<seed>/{val,test}_logits.npy, written by export_new_data.
Output  : one CSV row per file (frames compared, max and mean absolute difference, cells that change side of the
          threshold, fraction) and a one-line summary on stdout.
Run     : python compare_logit_exports.py A_DIR B_DIR --out FILE.csv [--thresholds 0.0] [--frames_per_file 0]
          (--frames_per_file 0 compares every frame; a positive value takes that many evenly spaced frames).
"""
import argparse
import csv
import glob
import os

import numpy as np


def compare_arrays(a, b, thresholds=(0.0,)):
    """Differences between two logit arrays of equal shape: max/mean absolute difference and decision flips per threshold."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    d = np.abs(a - b)
    out = {"cells": a.size, "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}
    for t in thresholds:
        out[f"flips_at_{t:g}"] = int(((a >= t) != (b >= t)).sum())
    return out


def compare_dirs(dir_a, dir_b, thresholds=(0.0,), frames_per_file=0):
    rows = []
    for f in sorted(glob.glob(os.path.join(dir_a, "*", "seed*", "*_logits.npy"))):
        rel = os.path.relpath(f, dir_a)
        g = os.path.join(dir_b, rel)
        if not os.path.exists(g):
            raise FileNotFoundError(g)
        a, b = np.load(f, mmap_mode="r"), np.load(g, mmap_mode="r")
        n = a.shape[0]
        idx = np.arange(n) if frames_per_file <= 0 or frames_per_file >= n else np.linspace(0, n - 1, frames_per_file).astype(int)
        res = compare_arrays(a[idx], b[idx], thresholds)
        rows.append({"file": rel, "frames": len(idx), **res})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_a")
    ap.add_argument("dir_b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.0])
    ap.add_argument("--frames_per_file", type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; choose another name")
    rows = compare_dirs(a.dir_a, a.dir_b, tuple(a.thresholds), a.frames_per_file)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    cells = sum(r["cells"] for r in rows)
    k = f"flips_at_{a.thresholds[0]:g}"
    print(f"files {len(rows)} cells {cells} max_abs_diff {max(r['max_abs_diff'] for r in rows):.4g} "
          f"mean_abs_diff {sum(r['mean_abs_diff'] * r['cells'] for r in rows) / cells:.4g} {k} {sum(r[k] for r in rows)} "
          f"({sum(r[k] for r in rows) / cells:.3g} of cells)")


if __name__ == "__main__":
    main()
