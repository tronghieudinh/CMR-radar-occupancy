"""Edge-cluster statistics of a label grid: how many 8-connected clusters the front-edge cells form per frame.

Purpose : the cluster factor |C|^-beta of the beta-safe loss only acts when a frame has several edge clusters of different
          sizes (with one cluster it cancels in the normalisation). This tool counts the clusters on real labels (TN6 diagnostic).
Edge    : the first `k_edge` occupied cells along each azimuth ray (column) within `r_max`, as in the loss.
Input   : a run folder with <part>_labels.npy [N, H, W] (row 0 nearest), the range of the grid (r_max_grid, metres).
Output  : mean and median number of clusters per sampled frame, mean number with at least c_min cells, and the mean share of the
          largest cluster among the edge cells.
Run     : python edge_clusters.py RUN --part val --r_grid 103 [--r_max 50] [--frames 60]   (Boreas: --r_grid 50)
"""
import argparse

import numpy as np
from scipy import ndimage


def edge_cluster_sizes(label, range_m, r_max=50.0, k_edge=2):
    """Sizes of the 8-connected clusters of the first k_edge occupied cells per column inside r_max."""
    occ = (np.asarray(label) > 0) & (range_m <= r_max)[:, None]
    edge = occ & (np.cumsum(occ, axis=0) <= k_edge)
    lab, n = ndimage.label(edge, structure=np.ones((3, 3)))
    return np.bincount(lab.ravel())[1:] if n else np.zeros(0, int)


def summarise(sizes_list, c_min=2):
    n = np.array([len(s) for s in sizes_list])
    big = np.array([int((s >= c_min).sum()) for s in sizes_list])
    share = np.array([s.max() / s.sum() for s in sizes_list if len(s)])
    return dict(frames=len(sizes_list), clusters_mean=float(n.mean()), clusters_median=float(np.median(n)),
                clusters_cmin_mean=float(big.mean()), largest_share_mean=float(share.mean()) if share.size else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--part", default="val"); ap.add_argument("--r_grid", type=float, required=True)
    ap.add_argument("--r_max", type=float, default=50.0); ap.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()
    lb = np.load(f"{a.run}/{a.part}_labels.npy", mmap_mode="r")
    rng_m = (np.arange(lb.shape[1]) + 0.5) * a.r_grid / lb.shape[1]
    idx = np.linspace(0, len(lb) - 1, min(a.frames, len(lb))).astype(int)
    print(summarise([edge_cluster_sizes(lb[i], rng_m, a.r_max) for i in idx]))


if __name__ == "__main__":
    main()
