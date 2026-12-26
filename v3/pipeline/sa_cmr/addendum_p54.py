"""Post-hoc analysis: the collision probability against the probability of the reachability event (prediction P5.4).

Purpose : P5.4 says Pr{Coll} <= Pr{H = 1} for every planner confined to the corridor: a path that touches a missed obstacle cell is a witness of the
          event H_K = 1, and H_K <= H. The registered run did not store Pr{H = 1}. This script recomputes the first-crossing thresholds of H, H_K, and
          H_{K,T} on the test frames of every RADIal network and evaluates the three probabilities at the thresholds that the registered run chose.
Input   : registered g4_x0_9_D25_W3_rows_*.csv (columns run, tier, alpha_c, method, planner, k, pr_coll), the run folders (test logits and labels),
          the registered scene (corridor from 9 m, stopping distance 25 m, half-width 3 m, A*).
Output  : one CSV, never overwritten: per registered row the probabilities pr_coll_recomputed (must equal the registered pr_coll), pr_H_K, pr_H,
          pr_H_KT, the number of frames with a collision but H_K = 0 (must be 0), and the ratio pr_coll / pr_H.
Run     : python addendum_p54.py --rows ROWS.csv --out OUT.csv [--jobs 6]
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import g4_planning as G4

SCENE = (9.0, 25.0, 3.0)


def probabilities(k, k_h, k_k, k_kg, coll):
    """At the coarse threshold index k, over frames: Pr{Coll}, Pr{H=1}, Pr{H_K=1}, Pr{H_KT=1}, and the number of frames with Coll but H_K = 0.
    The reachability losses are monotone: loss(k) = 1 exactly when k >= first crossing index of the frame."""
    h, hk, hkg = k >= k_h, k >= k_k, k >= k_kg
    return dict(pr_coll=float(coll.mean()), pr_H=float(h.mean()), pr_H_K=float(hk.mean()), pr_H_KT=float(hkg.mean()),
                coll_without_H_K=int((coll & ~hk).sum()), coll_without_H=int((coll & ~h).sum()))


def work(args):
    run, rows = args
    n = np.load(f"{run}/test_logits.npy", mmap_mode="r").shape[0]
    k_h, k_k, k_kg, found, coll = G4.plan_frames(run, "test", range(n), SCENE, "radial", ("astar",))
    out = []
    for r in rows:
        k = int(r["k"])
        p = probabilities(k, k_h[:, 0], k_k[:, 0], k_kg[:, 0], coll[:, 0, k])
        out.append(dict(run=run, tier=r["tier"], alpha_c=r["alpha_c"], method=r["method"], k=k, pr_coll_registered=r["pr_coll"],
                        ratio=p["pr_coll"] / p["pr_H"] if p["pr_H"] > 0 else float("nan"), **p))
    print(f"{run}: {len(out)} rows", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; give a new file name")
    by = {}
    with open(a.rows, newline="") as f:
        for r in csv.DictReader(f):
            by.setdefault(r["run"], []).append(r)
    with ProcessPoolExecutor(a.jobs) as ex:
        res = [x for part in ex.map(work, list(by.items())) for x in part]
    with open(a.out, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    print(f"{len(res)} rows written to {a.out}")


if __name__ == "__main__":
    main()
