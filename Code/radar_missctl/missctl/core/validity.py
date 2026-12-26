"""Validity of the guarantee (Section IV-E/F of the paper).

shift_ratio     rho = P_M(use) / P_M(labelled) of the same network at a fixed threshold, overall and per range bin.
                Proposition 3: under a shift, E[P_M(use)] <= sup_gamma rho(gamma) * alpha, separately in every group
                that carries its own guarantee (range bin, clutter level).
required_units  smallest number of exchangeable units (frames, blocks or driving days) that certifies alpha.
path_loss       H(gamma) = 1{ at least one reachable missed cell } per frame. Proposition 4: a mask-respecting
                planner can only collide through such a cell, so CRC/LTT on H bounds the collision probability of
                every mask-respecting planner at once.
"""
import math

import numpy as np

from .detection import range_bins, reach_level


def frame_miss(scores, labels, valid, gamma, bins=None, n_bins=0):
    """Per-frame P_M at threshold gamma: [n] overall, and [n, n_bins] per range bin if bins are given."""
    miss = (labels == 1) & valid & (scores < gamma)
    occ = (labels == 1) & valid
    pm = miss.sum((1, 2)) / np.maximum(occ.sum((1, 2)), 1)
    if bins is None:
        return pm
    pb = np.stack([miss[:, bins == b, :].sum((1, 2)) / np.maximum(occ[:, bins == b, :].sum((1, 2)), 1)
                   for b in range(n_bins)], axis=1)
    return pm, pb


def shift_ratio(lab, use, gamma=0.5, range_bin_edges=(0.0, 0.33, 0.66, 1.0)):
    """lab, use: (scores, labels, valid) of the labelled and use conditions. Returns dict(all=rho, bins=[rho_b])."""
    nb = len(range_bin_edges) - 1
    bins = range_bins(lab[0].shape[1], range_bin_edges)
    a, ab = frame_miss(*lab, gamma, bins, nb)
    b, bb = frame_miss(*use, gamma, bins, nb)
    return dict(all=float(b.mean() / max(a.mean(), 1e-12)),
                bins=[float(bb[:, k].mean() / max(ab[:, k].mean(), 1e-12)) for k in range(nb)])


def shift_bound(alpha, rho):
    """Upper bound of Proposition 3 on the expected miss probability under shift."""
    return float(rho) * float(alpha)


def required_units(alpha, B=1.0):
    """Smallest n with alpha >= B/(n+1): frames for rule (3), blocks for rule (4), days for a per-day guarantee."""
    return int(math.ceil(B / float(alpha) - 1.0))


def path_loss(scores, labels, valid, thresholds, seed_rows=1):
    """[n, G] indicator of at least one reachable missed cell (non-decreasing in the threshold)."""
    thresholds = np.asarray(thresholds)
    out = np.zeros((scores.shape[0], len(thresholds)))
    for i in range(scores.shape[0]):
        rho = reach_level(scores[i], valid[i], seed_rows)
        occ = (labels[i] == 1) & valid[i]
        r_occ = np.sort(rho[occ]) if occ.any() else np.array([np.inf])
        out[i] = (r_occ[0] < thresholds).astype(float)
    return out
