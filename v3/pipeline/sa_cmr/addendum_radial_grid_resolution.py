"""Fixed threshold grid against rank-based candidates under strictly increasing score maps (addendum B39a, RADIal, Major 14).

Purpose : the invariance of the threshold to strictly increasing score maps is exact for candidates that are order statistics of the
          scores and only approximate for a fixed grid of logits. Variant F is the registered fixed grid applied to the mapped scores
          h(s). Variant R replaces each mapped score by its rank score u = -20 + 40 * ECDF(h(s)), the ECDF taken over the pooled
          validation logits inside the region of interest, so that the fixed grid of u is a grid of order statistics. For each map h the
          CRC threshold is calibrated on the 18 validation recordings (recording tier, alpha 0.08) and the masks on the test
          recordings are compared with the masks of the identity map of the same variant.
Maps    : the three strictly increasing maps of the registered invariance check (tanh(x/10), x^3, exp(x/8)); the negative control is not used.
Identity: variant F with the identity map must equal the V1 and V3a rows of the registered TN2 run (own loss and PFA, 1e-9).
Input   : --runs, --registered_rows (tn2 rows), --out, --freeze_tag.
Output  : grid_resolution_rows_<ts>.csv (one row per network, map, variant, loss) and grid_resolution_summary_<ts>.csv.
Run     : python addendum_radial_grid_resolution.py --runs RUN [RUN ...] --registered_rows CSV --out DIR --freeze_tag TAG [--jobs 5]
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import addendum_radial_selection_split as S
import registered_radial as RR
import sa_cmr_core as C
import tn1_tn2_radial_val as T

ALPHA = 0.08
LOSSES = ("V1", "V3a")
MAPS = {k: v for k, v in T.TRANSFORMS.items() if k in ("identity", "tanh(x/10)", "x^3", "exp(x/8)")}
GRID_STEP = 40.0 / 1600
FRAME_STRIDE = 8                     # every 8th validation frame builds the empirical distribution of the rank score


def rank_score_fn(sorted_vals, h):
    """Score map s -> u = -20 + 40 * ECDF(h(s)), the ECDF given by the sorted pooled values of h(s)."""
    n = len(sorted_vals)
    return lambda s: -20.0 + 40.0 * np.searchsorted(sorted_vals, h(s), "right") / n


def pooled_roi_values(run, h, stride=FRAME_STRIDE):
    """Sorted h(logit) over the cells of the region of interest of every `stride`-th validation frame."""
    lg = np.load(f"{run}/val_logits.npy", mmap_mode="r")
    roi = (T.RANGE_M <= T.ROI_M)
    vals = np.concatenate([h(np.asarray(lg[i], np.float64))[roi].ravel() for i in range(0, lg.shape[0], stride)])
    return np.sort(vals)


def calibrate_and_score(P, losses, alpha=ALPHA):
    """{loss: (grid index, own loss over alpha, PFA)} on the test recordings after calibrating on all validation recordings."""
    ft = S.frames_of(P["test_units"])
    out = {}
    for v in losses:
        u = S.unit_means(P, P["slices"], v)
        k = T.gamma_index(C.crc_select_threshold(u, T.GRID, alpha))
        own, pfa = S.score(P, ft, k, v)
        out[v] = (k, own / alpha, pfa)
    return out


def mask_differences(run, f_ref, k_ref, f_other, k_other):
    """Number of region-of-interest cells of the test frames whose mask differs, and the number of cells, between two score maps and thresholds."""
    lg = np.load(f"{run}/test_logits.npy", mmap_mode="r")
    roi = np.broadcast_to((T.RANGE_M <= T.ROI_M)[:, None], lg.shape[1:])
    g_ref, g_other = T.GRID[k_ref], T.GRID[k_other]
    diff = total = 0
    for i in range(lg.shape[0]):
        s = np.asarray(lg[i], np.float64)
        diff += int((((f_ref(s) >= g_ref) != (f_other(s) >= g_other)) & roi).sum())
        total += int(roi.sum())
    return diff, total


def prep(run, fn):
    return RR.concat_parts(T.prep_run(run, {}, score_fn=fn, part="val"), T.prep_run(run, {}, score_fn=fn, part="test"))


def network_rows(run, alpha=ALPHA):
    T.use_variants("main")
    rows, ident = [], []
    ref = {}
    for hn, h in MAPS.items():
        fns = {"F": h}
        sv = pooled_roi_values(run, h)
        fns["R"] = rank_score_fn(sv, h)
        for var, fn in fns.items():
            P = prep(run, fn)
            res = calibrate_and_score(P, LOSSES, alpha)
            del P
            if hn == "identity":
                ref[var] = (fn, res)
                if var == "F":
                    ident += [dict(run=run, alpha=alpha, loss=v, own_loss=res[v][1] * alpha, pfa_roi=res[v][2]) for v in LOSSES]
            for v in LOSSES:
                f0, r0 = ref[var]
                k, own_ratio, pfa = res[v]
                diff, total = mask_differences(run, f0, r0[v][0], fn, k)
                shift = abs(float(h(T.GRID[r0[v][0]])) - T.GRID[k]) / GRID_STEP if var == "F" and np.isfinite(T.GRID[k]) and np.isfinite(T.GRID[r0[v][0]]) else float("nan")
                rows.append(dict(run=run, map=hn, variant=var, loss=v, k=k, own_ratio=own_ratio, pfa=pfa, cells_differ=diff, cells=total,
                                 share_differ=diff / total, threshold_shift_steps=shift, own_ratio_rel_change=(own_ratio - r0[v][1]) / r0[v][1],
                                 pfa_rel_change=(pfa - r0[v][2]) / r0[v][2]))
    return rows, ident


def check_identity(ident, registered):
    """Registered V1 and V3a rows (tier record, split 0, alpha 0.08, no vehicle branch) against the identity map of variant F."""
    n = 0
    for r in ident:
        hit = [x for x in registered if x["run"] == r["run"] and x["variant"] == r["loss"] and x["tier"] == "record" and x["split"] == "0"
               and abs(float(x["alpha"]) - r["alpha"]) < 1e-9 and x["alpha_veh"] in ("", None)]
        if len(hit) != 1:
            raise SystemExit(f"identity check: {len(hit)} registered rows for {r['run']} {r['loss']}")
        for col in ("own_loss", "pfa_roi"):
            if abs(float(hit[0][col]) - r[col]) > 1e-9:
                raise SystemExit(f"identity check failed for {r['run']} {r['loss']} {col}: {hit[0][col]} against {r[col]}")
        n += 1
    return n


def summarise(rows):
    out = []
    for hn in sorted({r["map"] for r in rows} - {"identity"}):
        for var in ("F", "R"):
            for v in LOSSES:
                rs = [r for r in rows if r["map"] == hn and r["variant"] == var and r["loss"] == v]
                if not rs:
                    continue
                sh = np.array([r["threshold_shift_steps"] for r in rs], float)
                out.append(dict(map=hn, variant=var, loss=v, networks=len(rs), max_cells_differ=max(r["cells_differ"] for r in rs),
                                max_share_differ=max(r["share_differ"] for r in rs), mean_share_differ=float(np.mean([r["share_differ"] for r in rs])),
                                max_abs_own_rel_change=max(abs(r["own_ratio_rel_change"]) for r in rs), max_abs_pfa_rel_change=max(abs(r["pfa_rel_change"]) for r in rs),
                                share_shift_le_1_step=float(np.mean(sh <= 1.0 + 1e-9)) if var == "F" else float("nan"),
                                max_shift_steps=float(np.nanmax(sh)) if var == "F" else float("nan")))
    return out


def work(args):
    run, = args
    t0 = time.time()
    out = network_rows(run)
    print(f"{run}: {time.time() - t0:.0f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--registered_rows", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True); ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r,) for r in a.runs]))
    rows = [r for rr, _ in res for r in rr]
    print("identity check passed for", check_identity([i for _, ii in res for i in ii], list(csv.DictReader(open(a.registered_rows)))), "rows", flush=True)
    RR.write_new(f"{a.out}/grid_resolution_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/grid_resolution_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
