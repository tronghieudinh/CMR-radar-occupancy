"""Baseline groups G1 and G2 for TN2 on the RADIal validation split (same resampling, grid and metrics as the V0-V4 driver).

Purpose : put the classical and the earlier-version baselines next to V0-V4 (design v3, section 3.2 "Four baseline groups").
G1      : fixed_uncal (logit 0 = probability 0.5), fixed_platt (Platt fit on the calibration recordings, threshold at
          probability 0.5), plugin (CRC without the 1/(n+1) margin), cfar (constant P_FA: smallest threshold whose
          calibration P_FA is at most the one of the fixed threshold).
G2      : crc_frame (frames as units), crc_block20 (contiguous blocks of 20 frames), crc_rangebin (one threshold per
          range bin, near <= 15 m and mid 15-50 m, frames as units), ltt_frame (Learn-then-Test, delta = 0.1,
          Hoeffding-Bentkus p-values, frames as units). All on the ROI 0-50 m uniform cell loss (variant V1 curves).
Not here: Temperature/range-temperature, LLC, LTS (they act on the probability map, not on one threshold; the v2
          package has them) and the per-entropy rule; the global polar H(gamma) baseline belongs to G4.
Input   : the per-run curves of tn1_tn2_radial_val.prep_run; options as in the V0-V4 driver.
Output  : rows with the same fields as tn2_rows (variant = rule name, tier = unit type) and the same summary.
Run     : python baselines_g1_g2.py --runs RUN [RUN ...] --labels_csv L --out DIR --splits 200 --jobs 10
Splits  : the random recording splits are identical to those of tn1_tn2_radial_val.cv_rows for the same seed.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import tn1_tn2_radial_val as T
from scipy import stats  # noqa: E402
import sa_cmr_core as C  # noqa: E402

GRID = T.GRID
K0 = int(np.searchsorted(GRID, 0.0))          # grid index of the logit 0 (probability 0.5)
CENTRES = np.concatenate(([GRID[1] - (GRID[2] - GRID[1])], GRID[1:]))   # representative logit of each histogram bin


def hb_pvalues(rhat, n, alpha):
    """Hoeffding-Bentkus p-values of H0: risk > alpha for observed risks `rhat` (losses in [0, 1], n units).
    Same formula as missctl.core.threshold.hb_pvalues of the v2 package (copied: the package versions differ between machines)."""
    rhat = np.asarray(rhat, np.float64)
    if n <= 0:
        return np.ones_like(rhat)
    x = np.clip(np.minimum(rhat, alpha), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(x <= 0, 0.0, x * np.log(np.where(x <= 0, 1.0, x) / alpha))
        t2 = np.where(x >= 1, 0.0, (1 - x) * np.log(np.where(x >= 1, 0.5, 1 - x) / (1 - alpha)))
    return np.minimum(np.minimum(np.exp(-n * (t1 + t2)), np.e * stats.binom.cdf(np.ceil(n * rhat), n, alpha)), 1.0)


def platt_threshold(h_occ, h_free, iters=30):
    """Platt scaling p = sigmoid(a x + b) fitted on grid histograms (IRLS); returns the logit where p = 0.5 (= -b/a)."""
    x = CENTRES
    n1, n0 = h_occ.astype(np.float64), h_free.astype(np.float64)
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * x + b)))
        w = (n1 + n0) * p * (1 - p) + 1e-9
        g = np.array([np.sum(n1 * x - (n1 + n0) * p * x), np.sum(n1 - (n1 + n0) * p)])
        Hm = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(Hm, g)
        a, b = a + step[0], b + step[1]
    return -b / a if a > 1e-6 else np.inf


def idx_of(value):
    return 0 if not np.isfinite(value) and value < 0 else min(len(GRID) - 1, max(1, int(np.searchsorted(GRID, value))))


def crc_k(units, alpha):
    g = C.crc_select_threshold(units, GRID, alpha)
    return T.gamma_index(g), bool(np.isfinite(g))


def plugin_k(units, alpha):
    risk = units.mean(0)
    bad = np.flatnonzero(risk > alpha + 1e-15)
    if bad.size and bad[0] == 0:
        return 0, False
    return (int(bad[0]) - 1 if bad.size else len(risk) - 1), True


def ltt_k(units, alpha, delta=0.1):
    p = hb_pvalues(units.mean(0), units.shape[0], alpha)
    fail = np.flatnonzero(p > delta)
    last = int(fail[0]) - 1 if fail.size else len(p) - 1
    return max(last, 0), last >= 0


def rangebin_metrics(P, fe, sl_ev, kn, km):
    c, n = P["cur"], P["cnt"]
    mn, mm = np.nan_to_num(c["miss_near"][fe, kn]), np.nan_to_num(c["miss_mid"][fe, km])
    on, om = n["n_occ_near"][fe], n["n_occ_mid"][fe]
    tot = on + om
    pm = np.where(tot > 0, (mn * on + mm * om) / np.maximum(tot, 1), np.nan)
    fn, fm = np.nan_to_num(c["fa_near"][fe, kn]), np.nan_to_num(c["fa_mid"][fe, km])
    fon, fom = n["n_free_near"][fe], n["n_free_mid"][fe]
    pfa = (fn * fon + fm * fom) / np.maximum(fon + fom, 1)
    out = dict(own_loss=float(np.nanmean(np.where(tot > 0, pm, 0))), pm_roi=float(np.nanmean(pm)),
               pm_near=float(np.nanmean(c["miss_near"][fe, kn])), pm_mid=float(np.nanmean(c["miss_mid"][fe, km])),
               pfa_roi=float(pfa.mean()), pfa_near=float(np.nanmean(c["fa_near"][fe, kn])), pfa_mid=float(np.nanmean(c["fa_mid"][fe, km])))
    fev = np.zeros(len(P["ids"]), bool); fev[fe] = True
    sel = fev[P["v_frame"]] if len(P["v_frame"]) else np.zeros(0, bool)
    near = ((P["v_row"][sel] + 0.5) * T.M_PER_ROW) <= T.NEAR_M
    miss = P["v_score"][sel] < np.where(near, GRID[kn], GRID[km])
    inl = P["v_in"][sel]
    out.update(n_veh_eval=int(sel.sum()), veh_miss_pooled=float(miss.mean()) if miss.size else np.nan,
               veh_miss_inlab=float(miss[inl].mean()) if inl.any() else np.nan,
               veh_miss_outlab=float(miss[~inl].mean()) if (~inl).any() else np.nan)
    per = []
    for unit in sl_ev:
        m = T.unit_mask(P["v_frame"][sel], unit)
        if m.any():
            per.append(miss[m].mean())
    out["veh_miss_unit"] = float(np.mean(per)) if per else np.nan
    return out


def baseline_split(P, run, sp, sl_cal, sl_ev, alphas):
    """All G1 and G2 rules calibrated on the recordings `sl_cal`, evaluated on the units `sl_ev` (pairs or lists of pairs)."""
    v1 = P["cur"]["V1"]
    rows = []
    fe = np.concatenate([T.unit_frames(u) for u in sl_ev])
    fc = np.concatenate([T.unit_frames(u) for u in sl_cal])
    base = dict(run=run, split=sp, alpha_veh="", n_veh_units="")

    def add(group, rule, tier, alpha, k, feasible, n_units, kk=None):
        met = rangebin_metrics(P, fe, sl_ev, *kk) if kk else T.eval_metrics(P, fe, sl_ev, k, "V1")
        rows.append({**base, "group": group, "variant": rule, "tier": tier, "alpha": alpha, "n_units": n_units,
                     "feasible": int(feasible), "k": k if not kk else kk[0], **met})

    beta = float(np.nanmean(P["cur"]["fa_roi"][fc, K0]))
    k_cfar = int(np.flatnonzero(np.nan_to_num(P["cur"]["fa_roi"][fc].mean(0), nan=0.0) <= beta + 1e-15)[0])
    t_platt = platt_threshold(P["extra"]["hist_occ"][fc].sum(0), P["extra"]["hist_free"][fc].sum(0))
    for al in sorted({a for v in alphas.values() for a in v}):
        add("G1", "fixed_uncal", "none", al, K0, True, 0)
        add("G1", "fixed_platt", "none", al, idx_of(t_platt), np.isfinite(t_platt), 0)
        add("G1", "cfar", "none", al, k_cfar, True, 0)
    frames = np.stack([v1[i] for i in fc])
    segs = T.flat_segments(sl_cal)
    blocks = [(segs[r_][0] + a, segs[r_][0] + b) for r_, a, b in C.build_gapped_subblocks([e - s for s, e in segs], T.SUB_L, 0, None) if b - a == T.SUB_L]
    bmat = np.stack([v1[a:b].mean(0) for a, b in blocks])
    for tier in ("record", "sub15"):
        units = T.make_units(sl_cal, tier)
        u1 = np.stack([v1[T.unit_frames(u)].mean(0) for u in units])
        for al in alphas[tier]:
            k, ok = plugin_k(u1, al)
            add("G1", "plugin", tier, al, k, ok, len(units))
    for al in alphas["sub15"]:
        k, ok = crc_k(frames, al); add("G2", "crc_frame", "frame", al, k, ok, len(fc))
        k, ok = crc_k(bmat, al); add("G2", "crc_block20", "block20", al, k, ok, len(blocks))
        k, ok = ltt_k(frames, al); add("G2", "ltt_frame", "frame", al, k, ok, len(fc))
        fn = np.nan_to_num(P["cur"]["miss_near"][fc]); fm = np.nan_to_num(P["cur"]["miss_mid"][fc])
        (kn, okn), (km, okm) = crc_k(fn, al), crc_k(fm, al)
        add("G2", "crc_rangebin", "frame", al, kn, okn and okm, len(fc), kk=(kn, km))
    return rows


def baseline_rows(P, run, n_splits, alphas, seed, n_cal=12):
    rng = np.random.default_rng(seed)
    R = len(P["slices"])
    rows = []
    for sp in range(n_splits):
        perm = rng.permutation(R)
        cal, ev = sorted(perm[:n_cal]), sorted(perm[n_cal:])
        rows += baseline_split(P, run, sp, [P["slices"][r] for r in cal], [P["slices"][r] for r in ev], alphas)
    return rows


def work(args):
    run, labels_csv, n_splits, alphas, seed = args
    t0 = time.time()
    P = T.prep_run(run, T.read_vehicles(labels_csv))
    rows = baseline_rows(P, run, n_splits, alphas, seed)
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
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    alphas = {"record": a.alphas_record, "sub15": a.alphas_sub}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r, a.labels_csv, a.splits, alphas, a.seed) for r in a.runs]))
    rows = [r for rr in res for r in rr]
    T.write_csv(f"{a.out}/g1g2_rows_{ts}.csv", rows)
    summ, _ = T.summarise(rows)
    grp = {(r["variant"], r["tier"]): r["group"] for r in rows}
    for s_ in summ:
        s_["group"] = grp[(s_["variant"], s_["tier"])]
    T.write_csv(f"{a.out}/g1g2_summary_{ts}.csv", summ)
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
