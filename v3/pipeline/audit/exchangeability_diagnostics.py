"""Diagnostics of the units used for calibration: how much they differ, whether the loss drifts with recording time, and whether
the networks agree on which units are hard (addendum B23). These are descriptive checks; none of them can establish exchangeability.

Purpose : from the stored per-unit losses of the registered run, report for each set of units (RADIal test recordings, Boreas held-out
          drives) the intraclass correlation of the unit loss (share of variance due to the unit), the Spearman correlation between
          the time order of the units and their mean loss with a permutation p value, and Kendall's W between the networks (RADIal)
          or seeds (Boreas) on the ranking of the units.
Input   : --radial_csv (b12_unit_losses_*.csv: run, loss, rule, alpha, unit_id, unit_loss), --boreas_csv (boreas_rows_*.csv: held_out,
          seed, pool, tier, alpha, loss_ratio), --out prefix.
Output  : `<prefix>_summary.csv` (one row per set of units); an existing file is never overwritten, a time stamp is added.
Run     : python exchangeability_diagnostics.py --radial_csv R --boreas_csv B --out results_prefix
"""
import argparse
import csv
import itertools
import os
import time
from datetime import datetime

import numpy as np

N_PERM = 100000
EXACT_MAX_N = 8                              # up to this many units all permutations are enumerated


def icc1(x):
    """ICC(1) of a units-by-replicates matrix: (MSB - MSW) / (MSB + (k - 1) MSW) from the one-way analysis of variance."""
    x = np.asarray(x, float)
    n, k = x.shape
    rm = x.mean(1)
    msb = k * np.sum((rm - x.mean()) ** 2) / (n - 1)
    msw = np.sum((x - rm[:, None]) ** 2) / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def ranks(v):
    """Average ranks (1 = smallest) with ties shared."""
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def spearman_permutation_p(a, b, seed=2026):
    """Two-sided permutation p value of the Spearman correlation: exact for up to EXACT_MAX_N units, else N_PERM random permutations
    ((count + 1) / (N_PERM + 1))."""
    n = len(a)
    obs = abs(spearman(a, b))
    if n <= EXACT_MAX_N:
        vals = [abs(spearman(a, np.asarray(b)[list(p)])) for p in itertools.permutations(range(n))]
        return float(np.mean(np.array(vals) >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    b = np.asarray(b)
    cnt = sum(abs(spearman(a, b[rng.permutation(n)])) >= obs - 1e-12 for _ in range(N_PERM))
    return float((cnt + 1) / (N_PERM + 1))


def kendall_w(x):
    """Kendall's coefficient of concordance of a units-by-raters matrix (average ranks, no tie correction)."""
    x = np.asarray(x, float)
    n, m = x.shape
    r = np.stack([ranks(x[:, j]) for j in range(m)], 1)
    s = np.sum((r.sum(1) - r.sum() / n) ** 2)
    return float(12 * s / (m ** 2 * (n ** 3 - n)))


def time_of_unit(name):
    """Hours since the epoch of a RADIal recording id (RECORD@YYYY-MM-DD_HH.MM.SS_...) or a Boreas drive name (boreas-YYYY-MM-DD-HH-MM)."""
    s = name.split("@", 1)[1][:19] if "@" in name else name[len("boreas-"):]
    fmt = "%Y-%m-%d_%H.%M.%S" if "@" in name else "%Y-%m-%d-%H-%M"
    return datetime.strptime(s, fmt).timestamp() / 3600.0


def matrix(rows, unit_key, rep_key, value_key):
    """Units-by-replicates matrix of the mean value, units sorted by name; returns (names, matrix)."""
    cell = {}
    for r in rows:
        cell.setdefault((r[unit_key], r[rep_key]), []).append(float(r[value_key]))
    units = sorted({u for u, _ in cell})
    reps = sorted({k for _, k in cell})
    return units, np.array([[np.mean(cell[(u, k)]) for k in reps] for u in units])


def describe(name, units, mat):
    """One summary row of a units-by-replicates matrix of losses over alpha."""
    t = np.array([time_of_unit(u) for u in units])
    mean_loss = mat.mean(1)
    return dict(set=name, n_units=len(units), n_replicates=mat.shape[1], icc1=icc1(mat), spearman_time=spearman(t, mean_loss),
                p_permutation=spearman_permutation_p(t, mean_loss), kendall_w=kendall_w(mat),
                min_unit=float(mean_loss.min()), max_unit=float(mean_loss.max()))


def read(path):
    return list(csv.DictReader(open(path)))


def build_summary(radial_rows, boreas_rows):
    out = []
    for key, loss, alpha in (("radial_v3a_rec_a08", "V3a", 0.08), ("radial_v1_rec_a08", "V1", 0.08), ("radial_v1_rec_a10", "V1", 0.10)):
        sel = [dict(r, ratio=float(r["unit_loss"]) / alpha) for r in radial_rows
               if r["loss"] == loss and r["rule"] == "record" and abs(float(r["alpha"]) - alpha) < 1e-9]
        units, mat = matrix(sel, "unit_id", "run", "ratio")
        out.append(describe(key, units, mat))
    sel = [r for r in boreas_rows if r["tier"] == "record" and r["pool"] == "primary_25" and abs(float(r["alpha"]) - 0.08) < 1e-9
           and r["feasible"] == "1"]
    units, mat = matrix(sel, "held_out", "seed", "loss_ratio")
    out.append(describe("boreas_drive_a08", units, mat))
    return out


def write(prefix, rows):
    if os.path.exists(prefix + "_summary.csv"):
        prefix = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
    with open(prefix + "_summary.csv", "x") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return prefix


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--radial_csv", required=True); ap.add_argument("--boreas_csv", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = build_summary(read(a.radial_csv), read(a.boreas_csv))
    print("written", write(a.out, rows))
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
