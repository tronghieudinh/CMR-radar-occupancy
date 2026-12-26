"""Validation loss of the exported last-epoch logits against the exported selected-checkpoint logits (addendum B9, prediction L1).

Purpose : the training loops select the checkpoint by the validation loss (FFT-RadNet: BCE; U-Net: BCE + 0.6 Dice, Dice per batch of
          16 frames, as in missctl.model.train). This recomputes that loss from the stored val logits and labels of both exports.
Input   : --best_root and --last_root, each holding <family>/seed<k>/{val_logits.npy,val_labels.npy}; --seeds.
Output  : a new CSV (mode x) with one row per family and seed: val loss of the selected and the last checkpoint and their difference.
"""
import argparse
import csv
import os
import time

import numpy as np

FAMILIES = {"radial_runs_balanced_fp32": 0.0, "radial_runs_balanced_unet_reversed": 0.6}   # family -> Dice weight


def bce_with_logits(z, y):
    z = z.astype(np.float64)
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def val_loss(z, y, dice_weight, batch=16):
    """Mean over frames of the batch losses: BCE (mean over cells) + dice_weight * (1 - (2 sum(p y) + 1) / (sum p + sum y + 1))."""
    tot, n = 0.0, len(z)
    for s in range(0, n, batch):
        zb, yb = np.asarray(z[s:s + batch], np.float64), np.asarray(y[s:s + batch], np.float64)
        loss = bce_with_logits(zb, yb)
        if dice_weight:
            p = 1.0 / (1.0 + np.exp(-zb))
            loss += dice_weight * (1.0 - (2.0 * (p * yb).sum() + 1.0) / (p.sum() + yb.sum() + 1.0))
        tot += loss * len(zb)
    return tot / n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--best_root", required=True)
    ap.add_argument("--last_root", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    rows = []
    for fam, dw in FAMILIES.items():
        for s in a.seeds:
            r = {}
            for tag, root in (("best", a.best_root), ("last", a.last_root)):
                d = os.path.join(root, fam, f"seed{s}")
                z = np.load(os.path.join(d, "val_logits.npy"), mmap_mode="r")
                y = np.load(os.path.join(d, "val_labels.npy"), mmap_mode="r")
                r[tag] = val_loss(z, y, dw)
            rows.append(dict(family=fam, seed=s, val_loss_selected=r["best"], val_loss_last=r["last"], difference=r["last"] - r["best"]))
            print(rows[-1], flush=True)
    path = os.path.join(a.out_dir, f"lastepoch_val_loss_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    main()
