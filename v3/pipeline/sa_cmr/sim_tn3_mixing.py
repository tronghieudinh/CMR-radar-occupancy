"""TN3 part A: Monte Carlo check of the gapped sub-block bound E[L_{n+1}] <= alpha + 4(n-R)/(n+1) beta(g).

Purpose : verify the bound of Theorem 2 on a process whose beta-mixing coefficient is known, and show
          where it carries content (4 beta(g) < alpha). Simulation only; it does not replace a measurement.
Model   : each recording is a stationary symmetric two-state Markov chain S_t (stay probability lam,
          second eigenvalue kappa = 2 lam - 1); frame score x_t = mu S_t + N(0,1); one occupied cell per frame,
          so the frame loss is 1{x_t < gamma}; a unit loss is the mean over the L frames of a sub-block.
          beta(g) <= |kappa|^g / 2 (data processing from the state chain; equality for the state process).
Input   : command-line options (lambdas, gaps, alphas, repetitions, seed, jobs, output CSV).
Output  : CSV, one row per (lam, g, alpha): n units, R, beta(g), bound, mean loss, excess over alpha, standard
          error, check excess <= bound + 3 SE, informative flag (4 beta(g) < alpha).
Run     : python sim_tn3_mixing.py --reps 5000 --jobs 16 --out results.csv
Domain  : two-state chains, mu = 2, L = 20, recording lengths of the RADIal validation split (18 recordings).
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "plan"))
import sa_cmr_core as C  # noqa: E402

VAL_LENGTHS = [11, 41, 290, 8, 228, 108, 179, 208, 5, 56, 31, 69, 75, 25, 1, 38, 110, 183]
MU, L = 2.0, 20
GRID = np.concatenate(([-np.inf], np.linspace(-3.0, MU + 3.0, 100)))


def beta_two_state(lam, g):
    """TV between the joint law of (S_t, S_{t+g}) and the product of marginals for the symmetric chain."""
    P = np.array([[lam, 1 - lam], [1 - lam, lam]])
    Pg = np.linalg.matrix_power(P, g)
    pi = np.array([0.5, 0.5])
    return 0.5 * float(np.abs(pi[:, None] * Pg - pi[:, None] * pi[None, :]).sum())


def chain(rng, T, lam):
    flips = rng.random(T) > lam
    s0 = rng.integers(0, 2)
    return (s0 + np.cumsum(flips)) % 2


def one_rep(rng, lam, blocks, alpha, sigma=0.0, record_unit=False):
    """One calibration/test draw. sigma: std of a per-recording random shift of the scores (recording effect)."""
    losses = []
    for r, T in enumerate(VAL_LENGTHS):
        rb = [b for b in blocks if b[0] == r]
        if not rb:
            continue
        s = chain(rng, T, lam)
        x = MU * s + sigma * rng.normal() + rng.normal(size=T)
        cs = np.concatenate([np.zeros((1, len(GRID))), np.cumsum(x[:, None] < GRID[None, :], axis=0)])
        for _, a, b in rb:
            losses.append((cs[b] - cs[a]) / (b - a))
    unit = np.array(losses)
    gam = C.crc_select_threshold(unit, GRID, alpha)
    Lt = int(rng.choice(VAL_LENGTHS)) if record_unit else L
    s = chain(rng, Lt, lam)
    xt = MU * s + sigma * rng.normal() + rng.normal(size=Lt)
    return 0.0 if not np.isfinite(gam) else float(np.mean(xt < gam)), unit.shape[0]


def run_cell(args):
    lam, g, alpha, reps, seed = args[:5]
    sigma = args[5] if len(args) > 5 else 0.0
    unit = args[6] if len(args) > 6 else "block"
    record_unit = unit == "record"
    blocks = ([(r, 0, T) for r, T in enumerate(VAL_LENGTHS)] if record_unit
              else [x for x in C.build_gapped_subblocks(VAL_LENGTHS, L, g, None) if x[2] - x[1] == L])
    R = len({b[0] for b in blocks})
    rng = np.random.default_rng([seed, int(lam * 1000), g, int(alpha * 1000), int(sigma * 100), int(record_unit)])
    vals = []
    n = len(blocks)
    for _ in range(reps):
        v, _ = one_rep(rng, lam, blocks, alpha, sigma, record_unit)
        vals.append(v)
    vals = np.array(vals)
    beta = abs(2 * lam - 1) ** g / 2
    bound = 4 * (n - R) / (n + 1) * beta if not record_unit else 0.0   # record units: i.i.d. units, plain CRC bound
    excess = float(vals.mean() - alpha)
    se = float(vals.std(ddof=1) / np.sqrt(reps))
    return dict(unit=unit, sigma_rec=sigma, lam=lam, g=g, alpha=alpha, n_units=n, R=R, beta_g=round(beta, 6), bound=round(bound, 6),
                mean_loss=round(float(vals.mean()), 5), excess=round(excess, 5), se=round(se, 5),
                check_excess_le_bound_plus_3se=int(excess <= bound + 3 * se),
                informative_4beta_lt_alpha=int(4 * beta < alpha), reps=reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", nargs="+", type=float, default=[0.5, 0.8, 0.9, 0.95, 0.99])
    ap.add_argument("--gaps", nargs="+", type=int, default=[0, 1, 5, 10, 15, 20, 40])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.04, 0.08])
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0.0], help="std of the per-recording score shift")
    ap.add_argument("--units", nargs="+", default=["block"], choices=["block", "record"])
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"output exists: {a.out}")
    cells = [(l, g, al, a.reps, a.seed, sg, u) for u in a.units for l in a.lams
             for g in (a.gaps if u == 'block' else [0]) for al in a.alphas for sg in a.sigmas]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        rows = list(ex.map(run_cell, cells))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r["check_excess_le_bound_plus_3se"]]
    print(f"{len(rows) - len(bad)}/{len(rows)} cells satisfy excess <= bound + 3 SE; "
          f"{sum(r['informative_4beta_lt_alpha'] for r in rows)} cells have an informative bound")
    for r in bad:
        print("VIOLATION", r)


if __name__ == "__main__":
    main()
