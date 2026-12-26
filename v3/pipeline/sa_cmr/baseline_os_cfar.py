"""Logit-domain 2D ordered-statistic CFAR baseline (G1, TN1) for the RADIal validation split.

Purpose : answer the reviewer question "why not a local adaptive threshold on the network output?" (design v3, section 17).
Score   : s' = s - q, where q(r, a) is the p-quantile (order statistic k = ceil(p * m), 1-based) of the logits in the
          reference ring around cell (r, a): window half-sizes `ref` (default 6, 6), guard half-sizes `guard` (default 2, 2)
          removed, window clipped at the grid edge (no wrap-around: both datasets use a sector, not 360 degrees); m is the
          number of valid reference cells. Computed in float64.
Rule    : one global threshold on s' chosen by the same CRC rule and the same units as SA-CMR at the same alpha, so that
          the comparison is on P_FA, vehicle miss and cost only (the local rule is not invariant to monotone score maps).
Input   : run directories as in tn1_tn2_radial_val, labels csv, alphas per tier.
Output  : rows with group "G1", variant "os_cfar_logit" and the same metric fields as the other baselines.
Run     : python baseline_os_cfar.py --runs RUN [RUN ...] --labels_csv L --out DIR --splits 200 --jobs 10
Splits  : identical to cv_rows / baseline_rows for the same seed (same permutation sequence).
"""
import argparse
import functools
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import tn1_tn2_radial_val as T
import baselines_g1_g2 as B

GUARD = (2, 2)
REF = (6, 6)
QUANTILE = 0.75


def os_cfar_background(s, guard=GUARD, ref=REF, p=QUANTILE):
    """Background level q(r, a): p-quantile order statistic of the reference ring of every cell (no wrap-around)."""
    s = np.asarray(s, np.float64)
    (gr, ga), (tr, ta) = guard, ref
    pad = np.pad(s, ((tr, tr), (ta, ta)), constant_values=np.nan)
    win = sliding_window_view(pad, (2 * tr + 1, 2 * ta + 1)).copy()          # [R, A, 2tr+1, 2ta+1]
    win[:, :, tr - gr:tr + gr + 1, ta - ga:ta + ga + 1] = np.nan               # guard cells and the cell itself
    flat = win.reshape(s.shape[0], s.shape[1], -1)
    m = np.sum(~np.isnan(flat), axis=-1)
    flat = np.where(np.isnan(flat), np.inf, flat)
    flat.sort(axis=-1)
    k = np.maximum(np.ceil(p * m).astype(int) - 1, 0)
    return np.take_along_axis(flat, k[..., None], axis=-1)[..., 0]


def os_cfar_scores(s, guard=GUARD, ref=REF, p=QUANTILE):
    """Normalised score s - q."""
    return np.asarray(s, np.float64) - os_cfar_background(s, guard, ref, p)


def os_cfar_rows(P, run, n_splits, alphas, seed, n_cal=12, name="os_cfar_logit"):
    """CRC on the OS-CFAR-normalised curves of `P` (built with score_fn=os_cfar_scores); same splits as baseline_rows."""
    rng = np.random.default_rng(seed)
    R = len(P["slices"])
    v1 = P["cur"]["V1"]
    rows = []
    for sp in range(n_splits):
        perm = rng.permutation(R)
        cal, ev = sorted(perm[:n_cal]), sorted(perm[n_cal:])
        sl_cal = [P["slices"][r] for r in cal]; sl_ev = [P["slices"][r] for r in ev]
        fe = np.concatenate([np.arange(a, b) for a, b in sl_ev])
        for tier in ("record", "sub15"):
            units = T.make_units(sl_cal, tier)
            u1 = np.stack([v1[a:b].mean(0) for a, b in units])
            for al in alphas[tier]:
                k, ok = B.crc_k(u1, al)
                met = T.eval_metrics(P, fe, sl_ev, k, "V1")
                rows.append(dict(run=run, split=sp, alpha_veh="", n_veh_units="", group="G1", variant=name,
                                 tier=tier, alpha=al, n_units=len(units), feasible=int(ok), k=k, **met))
    return rows


def variant_name(guard, ref, p):
    """Variant label: plain for the registered configuration, with the parameters for sweep configurations."""
    return "os_cfar_logit" if (tuple(guard), tuple(ref), p) == (GUARD, REF, QUANTILE) else f"os_cfar_logit_g{guard[0]}_r{ref[0]}_q{p}"


def work(args):
    run, labels_csv, n_splits, alphas, seed, guard, ref, p = args
    t0 = time.time()
    fn = functools.partial(os_cfar_scores, guard=guard, ref=ref, p=p)
    name = variant_name(guard, ref, p)
    P = T.prep_run(run, T.read_vehicles(labels_csv), score_fn=fn)
    rows = os_cfar_rows(P, run, n_splits, alphas, seed, name=name)
    print(f"{run}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--alphas_record", nargs="+", type=float, default=[0.08, 0.10])
    ap.add_argument("--alphas_sub", nargs="+", type=float, default=[0.04, 0.08])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--guard", type=int, default=GUARD[0], help="guard half-size (cells, both axes)")
    ap.add_argument("--ref", type=int, default=REF[0], help="reference half-size (cells, both axes)")
    ap.add_argument("--quantile", type=float, default=QUANTILE)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    alphas = {"record": a.alphas_record, "sub15": a.alphas_sub}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r, a.labels_csv, a.splits, alphas, a.seed, (a.guard,) * 2, (a.ref,) * 2, a.quantile) for r in a.runs]))
    rows = [r for rr in res for r in rr]
    T.write_csv(f"{a.out}/os_cfar_rows_{ts}.csv", rows)
    summ, _ = T.summarise(rows)
    for s_ in summ:
        s_["group"] = "G1"
    T.write_csv(f"{a.out}/os_cfar_summary_{ts}.csv", summ)
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
