"""TN1 and TN2 driver on the RADIal validation split (validation only; the test split stays locked).

Purpose : (TN1) check calibration invariance of Lemma 1 on stored logits (masks identical, thresholds map by h),
          with a negative control (a non-monotone map must break it); (TN2) ablation V0 -> V4 by repeated
          recording-level resampling of the validation recordings: calibrate on 12 recordings, evaluate on the
          other 6, many random splits. No test-split path exists in this file on purpose; the test run is
          written only after the design is frozen (v3/plan/DESIGN_TN1_TN6.md, section 11).
Input   : run folders (<run>/val_logits.npy, val_labels.npy, frame_ids_val.txt), RADIal labels.csv (vehicle
          points), options (splits, alphas, seed, jobs, output folder).
Output  : <out>/tn1_<ts>.csv, <out>/tn2_rows_<ts>.csv (one row per split, tier, alpha, variant) and
          <out>/tn2_summary_<ts>.csv (means, violation rates, deterministic checks). New files only.
Variants: V0 uniform cells 0-103 m; V1 + ROI 0-50 m; V2 + range weights exp(-r/25); V3a/V3b + front-edge
          clusters (beta 0.5 / 1.0, mu 0.5); V4 = V3a + vehicle branch, threshold min(gamma_safe, gamma_veh).
Tiers   : record (one unit per recording), sub15 and sub10 (gapped sub-blocks, L = 20, g = 15 / 10).
Run     : python tn1_tn2_radial_val.py --runs RUN [RUN ...] --labels_csv L --out DIR --splits 200 --jobs 10
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "plan"))
import sa_cmr_core as C  # noqa: E402

ROWS, COLS = 256, 224
M_PER_ROW = 103.0 / ROWS
DEG_PER_COL = 0.4
RANGE_M = (np.arange(ROWS) + 0.5) * M_PER_ROW
NEAR_M, ROI_M, VEH_WINDOW, SIGN = 15.0, 50.0, 5, -1
GRID = np.concatenate(([-np.inf], np.linspace(-20.0, 20.0, 1600)))   # fixed offline grid (theorem with fixed Gamma)
VARIANTS = {
    "V0": dict(r_max=103.0, r0=1e12, mu=0.0, beta=0.5),
    "V1": dict(r_max=50.0, r0=1e12, mu=0.0, beta=0.5),
    "V2": dict(r_max=50.0, r0=25.0, mu=0.0, beta=0.5),
    "V3a": dict(r_max=50.0, r0=25.0, mu=0.5, beta=0.5),
    "V3b": dict(r_max=50.0, r0=25.0, mu=0.5, beta=1.0),
}
MAIN_VARIANTS = dict(VARIANTS)
# full-range comparison (supplement): every variant weights and measures the whole 0-103 m range (V1 then equals V0)
FULL_VARIANTS = {k: dict(v, r_max=103.0) for k, v in VARIANTS.items()}
# TN6 sensitivity: one parameter at a time around the centre V3a (r0 25, mu 0.5, beta 0.5, c_min 2); the other values are registered
SENS_VARIANTS = {
    "V3a": VARIANTS["V3a"],
    "s_r0_15": dict(VARIANTS["V3a"], r0=15.0), "s_r0_40": dict(VARIANTS["V3a"], r0=40.0),
    "s_mu_0": dict(VARIANTS["V3a"], mu=0.0), "s_mu_0.25": dict(VARIANTS["V3a"], mu=0.25), "s_mu_0.75": dict(VARIANTS["V3a"], mu=0.75),
    "s_beta_0": dict(VARIANTS["V3a"], beta=0.0), "s_beta_1": dict(VARIANTS["V3a"], beta=1.0),
    "s_cmin_1": dict(VARIANTS["V3a"], c_min=1), "s_cmin_4": dict(VARIANTS["V3a"], c_min=4),
}


def use_variants(name):
    """Switch the global variant set ('main': V0-V3b, 'sens': the TN6 sweep, 'full': V0-V3b over 0-103 m) in place; the module-level code reads VARIANTS."""
    src = {"main": MAIN_VARIANTS, "sens": SENS_VARIANTS, "full": FULL_VARIANTS}[name]
    VARIANTS.clear()
    VARIANTS.update(src)


SEGMENTED_VAL = False   # True: a validation recording may be cut into several segments (alternative splits); its frames form one unit
TIERS = {"record": None, "sub15": 15, "sub10": 10}
SUB_L = 20
ROW_RANGE = np.repeat(RANGE_M[:, None], COLS, axis=1)


# ----------------------------------------------------------------------------- data
def rec_key(fid):
    return fid.split("@")[1].rsplit("_", 1)[0]


def rec_slices(ids):
    """(start, end) of each recording; raises if a recording is not one contiguous block."""
    out, seen, start = [], set(), 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or rec_key(ids[i]) != rec_key(ids[start]):
            k = rec_key(ids[start])
            if k in seen:
                raise ValueError(f"recording {k} is not contiguous")
            seen.add(k)
            out.append((start, i))
            start = i
    return out


def rec_segments(ids):
    """(start, end) of every maximal run of frames of one recording; a recording may appear in several segments."""
    out, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or rec_key(ids[i]) != rec_key(ids[start]):
            out.append((start, i)); start = i
    return out


def rec_groups(ids):
    """One entry per recording (in order of first appearance): the list of its (start, end) segments."""
    by = {}
    for a, b in rec_segments(ids):
        by.setdefault(rec_key(ids[a]), []).append((a, b))
    return list(by.values())


def read_vehicles(path):
    """frame id -> list of (row, col) cells of the vehicle radar points within the ROI (orientation s = -1)."""
    import csv as _csv
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in _csv.DictReader(f):
            R = float(row["radar_R_m"])
            if R == -1 or R > ROI_M:
                continue
            r = int(np.floor(R / M_PER_ROW))
            c = int(np.floor(COLS // 2 + SIGN * float(row["radar_A_deg"]) / DEG_PER_COL))
            if 0 <= r < ROWS and 0 <= c < COLS:
                out.setdefault(f"{row['dataset']}_{int(float(row['numSample'])):06d}", []).append((r, c))
    return out


def frame_stats(s, y, weights, grid):
    """Weighted curves of each variant and uniform miss / false-alarm curves of one frame."""
    out = {v: C.frame_safe_loss_curve(s, w, grid) for v, w in weights.items()}
    occ = y > 0
    for name, rm in (("roi", RANGE_M <= ROI_M), ("near", RANGE_M <= NEAR_M), ("mid", (RANGE_M <= ROI_M) & (RANGE_M > NEAR_M))):
        m = rm[:, None]
        so, sf = np.sort(s[m & occ]), np.sort(s[m & ~occ])
        out["miss_" + name] = np.searchsorted(so, grid, "left") / so.size if so.size else np.full(len(grid), np.nan)
        out["fa_" + name] = 1 - np.searchsorted(sf, grid, "left") / sf.size if sf.size else np.full(len(grid), np.nan)
    return out


def frame_weights(y):
    return {v: C.compute_beta_safe_weights(y, ROW_RANGE, r_max=p["r_max"], r0=p["r0"], k_edge=2, mu=p["mu"], beta=p["beta"], c_min=p.get("c_min", 2))[0]
            for v, p in VARIANTS.items()}


def prep_run(run, veh_cells, score_fn=None, part="val"):
    """All per-frame curves of one run and part. `score_fn` (optional) maps each frame's logit map to a new score map (baselines).
    part "val" needs contiguous recordings; other parts (the locked test part, used only by the registered driver) are cut into
    contiguous segments, listed in P["slices"], and P["groups"] lists the segments of each recording."""
    lg = np.load(f"{run}/{part}_logits.npy", mmap_mode="r")
    lb = np.load(f"{run}/{part}_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{run}/frame_ids_{part}.txt") if l.strip()]
    N, K = lg.shape[0], len(GRID)
    keys = list(VARIANTS) + [p + n for p in ("miss_", "fa_") for n in ("roi", "near", "mid")]
    cur = {k: np.zeros((N, K)) for k in keys}
    extra = {k: np.zeros((N, K), np.float32) for k in ("hist_occ", "hist_free")}      # logit histograms on the grid (Platt fit)
    cnt = {k: np.zeros(N) for k in ("n_occ_near", "n_occ_mid", "n_free_near", "n_free_mid")}
    vf, vs, vin, vrow = [], [], [], []
    roi_m, near_m = (RANGE_M <= ROI_M)[:, None], (RANGE_M <= NEAR_M)[:, None]
    for i in range(N):
        s = np.asarray(lg[i], dtype=np.float64)
        if score_fn is not None:
            s = score_fn(s)
        y = np.asarray(lb[i])
        st = frame_stats(s, y, frame_weights(y), GRID)
        for k in keys:
            cur[k][i] = st[k]
        occ = y > 0
        for nm_, m_ in (("near", near_m), ("mid", roi_m & ~near_m)):
            cnt["n_occ_" + nm_][i] = (m_ & occ).sum(); cnt["n_free_" + nm_][i] = (m_ & ~occ).sum()
        for nm_, sel_ in (("hist_occ", roi_m & occ), ("hist_free", roi_m & ~occ)):
            extra[nm_][i] = np.bincount(np.searchsorted(GRID[1:], s[sel_ & np.ones_like(s, bool)], "right"), minlength=len(GRID))[:len(GRID)]
        cells = veh_cells.get(ids[i], [])
        if cells:
            vsc = C.extract_vehicle_max_scores(s, np.array(cells), VEH_WINDOW)
            for (r, c), v in zip(cells, vsc):
                vf.append(i), vs.append(v), vin.append(bool(y[r, c] > 0)), vrow.append(r)
    return dict(ids=ids, cur=cur, extra=extra, cnt=cnt, v_frame=np.array(vf, int), v_score=np.array(vs), v_in=np.array(vin, bool),
                v_row=np.array(vrow, int), slices=(rec_groups(ids) if SEGMENTED_VAL else rec_slices(ids)) if part == "val" else rec_segments(ids), groups=rec_groups(ids))


# ----------------------------------------------------------------------------- calibration helpers
def gamma_index(g):
    return 0 if not np.isfinite(g) else int(np.searchsorted(GRID, g))


def flat_segments(units):
    """The (start, end) segments of units that are pairs or lists of pairs, in order."""
    return [seg for u in units for seg in ([u] if isinstance(u[0], (int, np.integer)) else u)]


def make_units(slices_cal, tier):
    """Unit index ranges (global frame indices) for the calibration recordings; a recording cut into segments (a list of pairs) is
    one unit in tier `record` and is split into sub-blocks segment by segment (a gap never spans two segments)."""
    if tier == "record":
        return list(slices_cal)
    segs = flat_segments(slices_cal)
    blocks = C.build_gapped_subblocks([e - s for s, e in segs], SUB_L, TIERS[tier], None)
    return [(segs[r][0] + a, segs[r][0] + b) for r, a, b in blocks if b - a == SUB_L]


def unit_frames(unit):
    """Frame indices of an evaluation unit: a (start, end) pair or a list of such pairs (a recording cut into segments)."""
    parts = [unit] if isinstance(unit[0], (int, np.integer)) else unit
    return np.concatenate([np.arange(a, b) for a, b in parts])


def unit_mask(vframe, unit):
    """Boolean mask over vehicle frame indices that fall in the unit."""
    parts = [unit] if isinstance(unit[0], (int, np.integer)) else unit
    m = np.zeros(len(vframe), bool)
    for a, b in parts:
        m |= (vframe >= a) & (vframe < b)
    return m


def veh_unit_curves(P, units):
    out = []
    for u in units:
        m = unit_mask(P["v_frame"], u)
        if m.any():
            sc = np.sort(P["v_score"][m])
            out.append(np.searchsorted(sc, GRID, "left") / sc.size)
    return np.array(out) if out else np.zeros((0, len(GRID)))


def eval_metrics(P, frames_eval, slices_eval, k, which):
    """Realised metrics on the evaluation frames at grid index k for the variant `which`."""
    c = P["cur"]
    nm = lambda key: float(np.nanmean(c[key][frames_eval, k])) if np.isfinite(c[key][frames_eval, k]).any() else np.nan
    out = dict(own_loss=float(c[which][frames_eval, k].mean()), pm_roi=nm("miss_roi"), pm_near=nm("miss_near"), pm_mid=nm("miss_mid"),
               pfa_roi=nm("fa_roi"), pfa_near=nm("fa_near"), pfa_mid=nm("fa_mid"))
    fe = np.zeros(len(P["ids"]), bool); fe[frames_eval] = True
    sel = fe[P["v_frame"]] if len(P["v_frame"]) else np.zeros(0, bool)
    miss = P["v_score"][sel] < GRID[k]
    inl = P["v_in"][sel]
    out["n_veh_eval"] = int(sel.sum())
    out["veh_miss_pooled"] = float(miss.mean()) if miss.size else np.nan
    out["veh_miss_inlab"] = float(miss[inl].mean()) if inl.any() else np.nan
    out["veh_miss_outlab"] = float(miss[~inl].mean()) if (~inl).any() else np.nan
    per = []
    for unit in slices_eval:
        m = unit_mask(P["v_frame"][sel], unit)
        if m.any():
            per.append(miss[m].mean())
    out["veh_miss_unit"] = float(np.mean(per)) if per else np.nan
    return out


def eval_split(P, run, sp, sl_cal, sl_ev, alphas, alpha_vehs):
    """Calibrate every variant and tier on the units cut from the recordings `sl_cal` and evaluate on the units `sl_ev`."""
    fe = np.concatenate([unit_frames(u) for u in sl_ev])
    rows = []
    for tier in TIERS:
        units = make_units(sl_cal, tier)
        if not units:
            continue
        mats = {v: np.stack([P["cur"][v][unit_frames(u)].mean(0) for u in units]) for v in VARIANTS}
        vmat = veh_unit_curves(P, units)
        for al in alphas[tier]:
            gam = {v: C.crc_select_threshold(mats[v], GRID, al) for v in VARIANTS}
            base = dict(run=run, split=sp, tier=tier, alpha=al, n_units=len(units))
            for v in VARIANTS:
                k = gamma_index(gam[v])
                rows.append({**base, "variant": v, "alpha_veh": "", "n_veh_units": "", "feasible": int(np.isfinite(gam[v])),
                             "k": k, **eval_metrics(P, fe, sl_ev, k, v)})
            for av in alpha_vehs:
                gv = C.crc_select_threshold(vmat, GRID, av)
                gj = min(gam["V3a"], gv)
                k = gamma_index(gj)
                rows.append({**base, "variant": "V4", "alpha_veh": av, "n_veh_units": vmat.shape[0],
                             "feasible": int(np.isfinite(gj)), "k": k, **eval_metrics(P, fe, sl_ev, k, "V3a")})
    return rows


def cv_rows(P, run, n_splits, alphas, alpha_vehs, seed, n_cal=12):
    rng = np.random.default_rng(seed)
    R = len(P["slices"])
    rows = []
    for sp in range(n_splits):
        perm = rng.permutation(R)
        cal, ev = sorted(perm[:n_cal]), sorted(perm[n_cal:])
        rows += eval_split(P, run, sp, [P["slices"][r] for r in cal], [P["slices"][r] for r in ev], alphas, alpha_vehs)
    return rows


# ----------------------------------------------------------------------------- TN1
TRANSFORMS = {
    "identity": lambda x: x,
    "tanh(x/10)": lambda x: np.tanh(x / 10.0),
    "x^3": lambda x: x ** 3,
    "exp(x/8)": lambda x: np.exp(x / 8.0),
    "sin(x) [NEGATIVE CONTROL]": np.sin,
}


def invariance_rows(run, veh_cells=None, alphas=((("record"), 0.08), (("sub15"), 0.04))):
    """Compare thresholds and masks of s and h(s) on the whole validation part (in-sample by design)."""
    lg = np.load(f"{run}/val_logits.npy", mmap_mode="r")
    lb = np.load(f"{run}/val_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{run}/frame_ids_val.txt") if l.strip()]
    sl = rec_slices(ids)
    w = [frame_weights(np.asarray(lb[i])) for i in range(lg.shape[0])]
    roi = (RANGE_M <= ROI_M)[:, None]
    rows = []
    for hn, h in TRANSFORMS.items():
        gh = np.concatenate(([-np.inf], np.sort(h(GRID[1:]))))
        ties = int(len(GRID) - len(np.unique(h(GRID[1:]))) - 1)
        curves = {v: np.zeros((lg.shape[0], len(GRID))) for v in ("V1", "V3a")}
        curves_h = {v: np.zeros((lg.shape[0], len(GRID))) for v in ("V1", "V3a")}
        for i in range(lg.shape[0]):
            s = np.asarray(lg[i], dtype=np.float64)
            for v in curves:
                curves[v][i] = C.frame_safe_loss_curve(s, w[i][v], GRID)
                curves_h[v][i] = C.frame_safe_loss_curve(h(s), w[i][v], gh)
        for tier, al in alphas:
            units = make_units(sl, tier)
            for v in curves:
                u = np.stack([curves[v][a:b].mean(0) for a, b in units])
                uh = np.stack([curves_h[v][a:b].mean(0) for a, b in units])
                g, g_h = C.crc_select_threshold(u, GRID, al), C.crc_select_threshold(uh, gh, al)
                mapped = h(g) if np.isfinite(g) else -np.inf
                dthr = 0.0 if (not np.isfinite(g) and not np.isfinite(g_h)) else abs(float(g_h) - float(mapped))
                ndiff = 0
                for i in range(lg.shape[0]):
                    s = np.asarray(lg[i], dtype=np.float64)
                    ndiff += int((((s >= g) != (h(s) >= g_h)) & roi).sum())
                rows.append(dict(run=run, transform=hn, tier=tier, alpha=al, variant=v, gamma=float(g), gamma_h=float(g_h),
                                 abs_threshold_diff=dthr, mask_cells_differ=ndiff, grid_ties=ties,
                                 max_unit_loss_diff=float(np.abs(u - uh).max())))
    return rows


# ----------------------------------------------------------------------------- summary and main
def summarise(rows):
    keys = ["own_loss", "pm_roi", "pm_near", "pm_mid", "pfa_roi", "pfa_near", "pfa_mid", "veh_miss_pooled", "veh_miss_unit",
            "veh_miss_inlab", "veh_miss_outlab"]
    groups = {}
    for r in rows:
        groups.setdefault((r["run"], r["tier"], r["alpha"], r["variant"], r["alpha_veh"]), []).append(r)
    out = []
    for (run, tier, al, v, av), rs in groups.items():
        d = dict(run=run, tier=tier, alpha=al, variant=v, alpha_veh=av, splits=len(rs), feasible_rate=float(np.mean([r["feasible"] for r in rs])),
                 n_units=float(np.mean([r["n_units"] for r in rs])))
        for k in keys:
            vals = np.array([r[k] for r in rs], float)
            d[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        d["violation_own_loss"] = float(np.mean([r["own_loss"] > al + 1e-12 for r in rs]))
        if v == "V4":
            vm = np.array([r["veh_miss_unit"] for r in rs], float)
            d["violation_veh_unit"] = float(np.mean(vm[np.isfinite(vm)] > av + 1e-12)) if np.isfinite(vm).any() else np.nan
        out.append(d)
    # deterministic check P2.1: V4 never has a lower P_FA nor a higher vehicle miss than V3a on the same split
    idx = {(r["run"], r["split"], r["tier"], r["alpha"], r["variant"], r["alpha_veh"]): r for r in rows}
    bad = 0
    for (run, sp, tier, al, v, av), r in idx.items():
        if v != "V4":
            continue
        r3 = idx[(run, sp, tier, al, "V3a", "")]
        if r["pfa_roi"] < r3["pfa_roi"] - 1e-12 or (np.isfinite(r["veh_miss_pooled"]) and r["veh_miss_pooled"] > r3["veh_miss_pooled"] + 1e-12):
            bad += 1
    return out, bad


def write_csv(path, rows):
    if os.path.exists(path):
        sys.exit(f"output exists: {path}")
    keys = list(dict.fromkeys(k for r in rows for k in r))   # union: rows may carry different optional fields
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def work(args):
    run, labels_csv, n_splits, alphas, alpha_vehs, seed, do_tn1 = args[:7]
    use_variants(args[7] if len(args) > 7 else "main")
    t0 = time.time()
    P = prep_run(run, read_vehicles(labels_csv))
    rows = cv_rows(P, run, n_splits, alphas, alpha_vehs, seed)
    tn1 = invariance_rows(run) if do_tn1 else []
    print(f"{run}: {len(P['ids'])} frames, {len(P['slices'])} recordings, {len(P['v_frame'])} vehicles, {time.time() - t0:.0f} s", flush=True)
    return rows, tn1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--alphas_record", nargs="+", type=float, default=[0.08, 0.10])
    ap.add_argument("--alphas_sub", nargs="+", type=float, default=[0.04, 0.08])
    ap.add_argument("--alpha_veh", nargs="+", type=float, default=[0.10, 0.15, 0.20])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tn1", action="store_true", help="also run the invariance check (slower)")
    ap.add_argument("--variants", choices=["main", "sens"], default="main", help="sens: the TN6 sensitivity sweep around V3a")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    alphas = {"record": a.alphas_record, "sub15": a.alphas_sub, "sub10": a.alphas_sub}
    jobs = [(r, a.labels_csv, a.splits, alphas, a.alpha_veh, a.seed, a.tn1, a.variants) for r in a.runs]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, jobs))
    rows = [r for rr, _ in res for r in rr]
    write_csv(f"{a.out}/tn2_rows_{ts}.csv", rows)
    summ, bad = summarise(rows)
    write_csv(f"{a.out}/tn2_summary_{ts}.csv", summ)
    tn1 = [r for _, t in res for r in t]
    if tn1:
        write_csv(f"{a.out}/tn1_{ts}.csv", tn1)
        good = [r for r in tn1 if "NEGATIVE" not in r["transform"]]
        ctrl = [r for r in tn1 if "NEGATIVE" in r["transform"]]
        print(f"TN1: max mask difference over valid transforms = {max(r['mask_cells_differ'] for r in good)}, "
              f"max threshold diff = {max(r['abs_threshold_diff'] for r in good):.2e}; negative control differs in "
              f"{sum(r['mask_cells_differ'] > 0 for r in ctrl)}/{len(ctrl)} rows")
    print(f"TN2: {len(rows)} rows; deterministic check P2.1 violations (V4 vs V3a): {bad}")


if __name__ == "__main__":
    main()
