"""Distribution of the realised loss over evaluation units (addendum B39b, Major 15 of the review).

Purpose : report, for the registered rules, how the loss over alpha spreads over the test recordings (RADIal) and the held-out drives
          (Boreas): mean, median, standard deviation, quantiles, extremes, and the share of units above 1. No new measurement; the
          input files are the unit-level results of earlier runs.
Identity: the threshold index k of every RADIal network and unit in the unit-level file must equal k of the registered row, and the
          mean of loss_ratio over the Boreas drives must equal the mean of the registered rows (1e-9); otherwise the run stops.
          (own_loss of the registered rows is a mean over frames, so it is not the mean over units.)
Input   : --unit_losses (b12_unit_losses_*.csv), --registered_tn2 (tn2_rows_*.csv), --boreas_rows (boreas_rows_*.csv), --out.
Output  : unit_distribution_<ts>.csv in --out (new file only).
Run     : python addendum_unit_distribution.py --unit_losses CSV --registered_tn2 CSV --boreas_rows CSV --out DIR
"""
import argparse
import csv
import os
import time

import numpy as np

import registered_radial as RR

TOL = 1e-9
QS = (10, 25, 75, 90)


def describe(per_net, label):
    """Statistics of `per_net` = {network: array of loss/alpha over the units}, averaged over networks, and of the network mean per unit."""
    A = np.stack([per_net[k] for k in sorted(per_net)])            # networks x units
    row = dict(label=label, n_networks=A.shape[0], n_units=A.shape[1])
    row.update(mean=float(A.mean()), median=float(np.median(A, axis=1).mean()), sd=float(A.std(axis=1, ddof=1).mean()),
               min=float(A.min(axis=1).mean()), max=float(A.max(axis=1).mean()))
    for q in QS:
        row[f"q{q}"] = float(np.percentile(A, q, axis=1).mean())
    row["share_units_over1_pairs"] = float((A > 1).mean())          # over (network, unit) pairs
    m = A.mean(axis=0)                                              # network mean of every unit
    row.update(unit_mean_min=float(m.min()), unit_mean_max=float(m.max()), n_units_mean_over1=int((m > 1).sum()),
               median_le_mean=int(np.median(A, axis=1).mean() <= A.mean() + 1e-12))
    return row


def radial_groups(unit_rows, rule, loss, alpha):
    """{run: loss/alpha over the units, ordered by unit_id} for one rule, loss variant, and alpha."""
    out = {}
    for r in unit_rows:
        if r["rule"] == rule and r["loss"] == loss and abs(float(r["alpha"]) - alpha) < 1e-9:
            out.setdefault(r["run"], []).append((r["unit_id"], float(r["unit_loss"]) / alpha))
    return {k: np.array([x for _, x in sorted(v)]) for k, v in out.items()}


def check_radial(groups, registered, loss, alpha, rule, unit_rows):
    """Threshold index of every network in the unit-level file against k of the registered rows (split 0); returns the number compared."""
    n = 0
    for run in groups:
        ks = {int(r["k"]) for r in unit_rows if r["run"] == run and r["rule"] == rule and r["loss"] == loss and abs(float(r["alpha"]) - alpha) < 1e-9}
        hit = [r for r in registered if r["run"] == run and r["variant"] == loss and r["tier"] == rule and r["split"] == "0"
               and abs(float(r["alpha"]) - alpha) < 1e-9 and r["alpha_veh"] in ("", None)]
        if len(hit) != 1:
            raise SystemExit(f"identity: {len(hit)} registered rows for {run} {loss} {rule} {alpha}")
        if ks != {int(hit[0]["k"])}:
            raise SystemExit(f"identity check failed for {run} {loss} {rule} {alpha}: k {hit[0]['k']} against {sorted(ks)}")
        n += 1
    return n


def boreas_groups(rows, pool, alpha):
    """{seed: loss_ratio over the held-out drives (ordered by drive)} of the drive rule on one pool."""
    out = {}
    for r in rows:
        if r["pool"] == pool and r["variant"] == "crc_drive" and abs(float(r["alpha"]) - alpha) < 1e-9:
            out.setdefault(int(r["seed"]), []).append((r["held_out"], float(r["loss_ratio"])))
    return {k: np.array([x for _, x in sorted(v)]) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--unit_losses", required=True); ap.add_argument("--registered_tn2", required=True)
    ap.add_argument("--boreas_rows", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    units = list(csv.DictReader(open(a.unit_losses)))
    reg = list(csv.DictReader(open(a.registered_tn2)))
    boreas = list(csv.DictReader(open(a.boreas_rows)))
    rows, checked = [], 0
    for loss, alpha in (("V3a", 0.08), ("V1", 0.08), ("V1", 0.10)):
        g = radial_groups(units, "record", loss, alpha)
        if not g:
            continue
        checked += check_radial(g, reg, loss, alpha, "record", units)
        rows.append(dict(dataset="RADIal", rule=f"{loss} recording", alpha=alpha, **describe(g, f"RADIal {loss} recording alpha {alpha}")))
    for pool in ("primary_25", "unseen_15"):
        g = boreas_groups(boreas, pool, 0.08)
        ref = [float(r["loss_ratio"]) for r in boreas if r["pool"] == pool and r["variant"] == "crc_drive" and abs(float(r["alpha"]) - 0.08) < 1e-9]
        if abs(np.mean([v.mean() for v in g.values()]) - np.mean(ref)) > TOL:
            raise SystemExit("identity check failed for Boreas " + pool)
        checked += 1
        rows.append(dict(dataset="Boreas", rule="drive", alpha=0.08, **describe(g, f"Boreas drive rule {pool} alpha 0.08")))
    print("identity checks passed:", checked)
    os.makedirs(a.out, exist_ok=True)
    RR.write_new(f"{a.out}/unit_distribution_{time.strftime('%Y%m%d_%H%M%S')}.csv", rows)
    for r in rows:
        print(r["label"], {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k in ("mean", "median", "sd", "min", "max", "share_units_over1_pairs", "n_units_mean_over1")})


if __name__ == "__main__":
    main()
