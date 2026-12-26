"""TN4 simulation: unclipped delayed counterfactual ACI on synthetic sequences (bound of Theorem 3).

Purpose : check the long-run bound  avg loss <= alpha + 1/(eta N) + (Delta+1)(1-alpha)/N  (and the lower
          bound) on stationary, shifted and adversarial sequences, and show where clipping breaks it.
Model   : one occupied cell per frame, frame loss = 1{s_t < gamma}; scenarios: iid scores, a step shift of
          the score mean, and hard frames (every finite threshold misses).
Input   : options (alphas, delays, eta, length, repetitions, seed, output CSV).
Output  : CSV per (scenario, alpha, delay): mean and worst average loss of the unclipped and clipped
          trackers, bound, number of violations of the upper and lower bound.
Run     : python sim_tn4_aci.py --out results.csv
Domain  : synthetic losses in [0,1] on a fixed ascending threshold grid; fixed delay.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tests.test_sa_cmr_core import _run_aci  # noqa: E402  (independent reference implementation, tested against the core class)

GAM = np.linspace(-3, 3, 121)


def scenario(name, rng, T):
    if name == "iid":
        return rng.normal(size=T)
    if name == "shift":
        return rng.normal(size=T) - np.where(np.arange(T) > T // 2, 1.5, 0.0)
    if name == "hard":
        return np.full(T, -10.0)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.04, 0.08, 0.12])
    ap.add_argument("--delays", nargs="+", type=int, default=[0, 1, 10, 40])
    ap.add_argument("--eta", type=float, default=0.02)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"output exists: {a.out}")
    rng = np.random.default_rng(a.seed)
    rows = []
    for sc in ("iid", "shift", "hard"):
        for al in a.alphas:
            for d in a.delays:
                u, c = [], []
                for _ in range(a.reps):
                    s = scenario(sc, rng, a.T)
                    u.append(np.mean([l for _, l in _run_aci(s, al, a.eta, d, GAM, clip=False)]))
                    c.append(np.mean([l for _, l in _run_aci(s, al, a.eta, d, GAM, clip=True)]))
                u, c = np.array(u), np.array(c)
                up = al + 1 / (a.eta * a.T) + (d + 1) * (1 - al) / a.T
                lo = al - (1 + (d + 1) * a.eta * al) / (a.eta * a.T)
                rows.append(dict(scenario=sc, alpha=al, delay=d, T=a.T, eta=a.eta, upper_bound=round(up, 5),
                                 lower_bound=round(lo, 5), unclipped_mean=round(float(u.mean()), 5),
                                 unclipped_max=round(float(u.max()), 5), unclipped_min=round(float(u.min()), 5),
                                 unclipped_violations=int(((u > up + 1e-12) | (u < lo - 1e-12)).sum()),
                                 clipped_mean=round(float(c.mean()), 5), clipped_max=round(float(c.max()), 5),
                                 clipped_violations=int((c > up + 1e-12).sum()), reps=a.reps))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("unclipped violations:", sum(r["unclipped_violations"] for r in rows),
          "| clipped violations:", sum(r["clipped_violations"] for r in rows), "of", len(rows) * a.reps, "runs")


if __name__ == "__main__":
    main()
