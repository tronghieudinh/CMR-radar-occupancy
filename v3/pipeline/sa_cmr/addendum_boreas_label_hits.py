"""How much of the Boreas "occupied" label is an obstacle that the lidar hit (addendum B49).

Purpose : a Boreas cell is labeled 1 when the lidar did not observe it as free, which covers obstacle returns and also every cell
          behind an obstacle or beyond the lidar ground coverage. This measures the share of occupied cells (and of the front-edge
          cells of the safe loss) that carry an obstacle return, i.e. label 1 and observed.
Shares  : occ_hit      = occupied cells with a return / occupied cells;
          occ_hit_w    = the same with the range weight exp(-r/r0) of the safe loss;
          edge_hit     = the same as occ_hit for the first k_edge occupied cells of each azimuth column.
Input   : a prepared Boreas folder with labels.npy, observed.npy [N,H,W], frame_ids.txt and meta.json (r_max).
Output  : label_hits_<timestamp>.csv in --out, one row per drive and one pooled row ("all"; cell counts are summed).
Run     : python addendum_boreas_label_hits.py DATA --out DIR
"""
import argparse
import csv
import json
import os
import time

import numpy as np

KEYS = ("occ", "occ_hit", "occ_w", "occ_hit_w", "edge", "edge_hit")


def frame_counts(label, observed, r_max, r0=25.0, k_edge=2):
    """Cell counts of one frame [H, W]; row 0 is the nearest range."""
    r = (np.arange(label.shape[0]) + 0.5) * r_max / label.shape[0]
    occ = np.asarray(label) > 0
    hit = occ & np.asarray(observed, bool)
    edge = occ & (np.cumsum(occ, axis=0) <= k_edge)
    w = np.exp(-r / r0)[:, None]
    return dict(occ=occ.sum(), occ_hit=hit.sum(), occ_w=(occ * w).sum(), occ_hit_w=(hit * w).sum(),
                edge=edge.sum(), edge_hit=(edge & hit).sum())


def shares(counts):
    return {k: float(counts[k] / counts[k.replace("_hit", "")]) for k in ("occ_hit", "occ_hit_w", "edge_hit")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    labels = np.load(os.path.join(a.data, "labels.npy"), mmap_mode="r")
    observed = np.load(os.path.join(a.data, "observed.npy"), mmap_mode="r")
    with open(os.path.join(a.data, "meta.json")) as f:
        r_max = json.load(f)["r_max"]
    with open(os.path.join(a.data, "frame_ids.txt")) as f:
        drives = [line.strip().rsplit("-", 1)[0] for line in f if line.strip()]     # <drive>-<block>_<stamp>
    assert len(drives) == len(labels) == len(observed), "frame_ids, labels and observed differ in length"
    total = {}
    for i, d in enumerate(drives):
        c = frame_counts(labels[i], observed[i], r_max)
        for name in (d, "all"):
            t = total.setdefault(name, dict.fromkeys(("frames",) + KEYS, 0))
            t["frames"] += 1
            for k in KEYS:
                t[k] += c[k]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"label_hits_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    with open(path, "x", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["drive", "frames", "occ_hit", "occ_hit_w", "edge_hit"])
        for name in sorted(total):
            s = shares(total[name])
            wr.writerow([name, total[name]["frames"]] + [f"{s[k]:.6f}" for k in ("occ_hit", "occ_hit_w", "edge_hit")])
            print(name, total[name]["frames"], {k: round(v, 4) for k, v in s.items()})
    print(path)


if __name__ == "__main__":
    main()
