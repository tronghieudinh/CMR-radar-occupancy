"""Robustness analyses on RADIal (addendum B33): calibration across days, the gap g of the sub-block tier, and a temperature baseline fitted on separate recordings.

Purpose : B33a  calibrate on all recordings of one day and evaluate on all recordings of the other day (RADIal has two days), against random
                splits of the same sizes.
          B33b  sweep the gap g of the sub-block tier (L = 20), calibrating on the 18 validation recordings and evaluating on the 16 test recordings.
          B33c  temperature by range band fitted on 6 recordings and CRC (uniform cell loss) on the other 12, against fitting and calibrating on
                the same 12 recordings (the registered protocol) and against no transform.
Data    : the ten registered networks (selected checkpoints); validation and test logits are read from the run folders.
Identity: B33a/b use the V3a rows of TN2 and B33c the V1 rows of TN2 and the temperature rows of G1 (calibrated on all 18 validation recordings):
          values must agree to 1e-9 with the registered rows or the run stops.
Input   : --analysis day|gap|tempsplit, --runs, --registered_rows (TN2 rows; for tempsplit also --registered_lts_rows), --out, --freeze_tag.
Output  : <analysis>_rows_<ts>.csv and <analysis>_summary_<ts>.csv in --out.
Run     : python addendum_radial_robustness.py --analysis day --runs RUN [RUN ...] --registered_rows CSV --out DIR --freeze_tag TAG
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import baseline_lts as L
import registered_radial as RR
import sa_cmr_core as C
import tn1_tn2_radial_val as T

ALPHAS_DAY = {("2020-11-22", "2020-11-21"): (0.06, 0.08, 0.10), ("2020-11-21", "2020-11-22"): (0.10, 0.12)}
GAPS = (0, 5, 10, 15, 20, 25, 30)
ALPHAS_GAP = (0.04, 0.08)
ALPHAS_TEMP = (0.08, 0.10)
N_RANDOM, N_TEMP_SPLITS, SEED = 50, 5, 2026


def set_variants(names):
    """Keep only the named variants of tn1_tn2_radial_val (the module-level code reads T.VARIANTS)."""
    keep = {n: dict(T.MAIN_VARIANTS[n]) for n in names}
    T.VARIANTS.clear()
    T.VARIANTS.update(keep)


def load_P(run, names, score_fn=None):
    """Validation and test curves of a run in one structure (validation frames first); no vehicle annotation is needed."""
    set_variants(names)
    return RR.concat_parts(T.prep_run(run, {}, score_fn=score_fn, part="val"), T.prep_run(run, {}, score_fn=score_fn, part="test"))


def day_of(P, unit):
    start = unit[0] if isinstance(unit[0], (int, np.integer)) else unit[0][0]
    return T.rec_key(P["ids"][start]).split("_")[0]


def unit_mats(P, units, name):
    return np.stack([P["cur"][name][T.unit_frames(u)].mean(0) for u in units])


def evaluate(P, cal_units, test_units, alpha, variant, k=None):
    """Threshold of the variant calibrated on `cal_units` (or the given index k) and its realized metrics on the test recordings."""
    g = C.crc_select_threshold(unit_mats(P, cal_units, variant), T.GRID, alpha)
    k = T.gamma_index(g) if k is None else k
    ft = np.concatenate([T.unit_frames(u) for u in test_units])
    per_rec = float(np.mean([P["cur"][variant][T.unit_frames(u), k].mean() for u in test_units]))
    return dict(feasible=int(np.isfinite(g)), k=k, own_ratio_rec=per_rec / alpha, own_ratio_pooled=float(P["cur"][variant][ft, k].mean()) / alpha,
                pm_ratio=float(np.nanmean(P["cur"]["miss_roi"][ft, k])) / alpha, pfa=float(np.nanmean(P["cur"]["fa_roi"][ft, k])))


def day_rows(P, run, n_random=N_RANDOM, seed=SEED):
    """B33a: day-out rows and random-split rows of the same sizes, for V3a and V1."""
    units = list(P["slices"]) + list(P["test_units"])
    day = [day_of(P, u) for u in units]
    rows = []
    rng = np.random.default_rng(seed)
    for (d_from, d_to), alphas in ALPHAS_DAY.items():
        cal = [u for u, d in zip(units, day) if d == d_from]
        test = [u for u, d in zip(units, day) if d == d_to]
        perms = [rng.permutation(len(units)) for _ in range(n_random)]
        for al in alphas:
            for v in ("V3a", "V1"):
                base = dict(run=run, direction=f"{d_from}->{d_to}", n_cal=len(cal), n_test=len(test), alpha=al, variant=v)
                rows.append(dict(base, kind="day", split=0, **evaluate(P, cal, test, al, v)))
                for sp, perm in enumerate(perms):
                    rc, rt = [units[i] for i in perm[:len(cal)]], [units[i] for i in perm[len(cal):]]
                    rows.append(dict(base, kind="random", split=sp, n_test=len(rt), **evaluate(P, rc, rt, al, v)))
    return rows


def units_with_gap(slices, gap):
    """Sub-blocks of 20 frames with a gap of `gap` frames, cut inside each validation recording (as tn1_tn2_radial_val.make_units)."""
    segs = T.flat_segments(slices)
    blocks = C.build_gapped_subblocks([e - s for s, e in segs], T.SUB_L, gap, None)
    return [(segs[r][0] + a, segs[r][0] + b) for r, a, b in blocks if b - a == T.SUB_L]


def gap_rows(P, run, gaps=GAPS, alphas=ALPHAS_GAP):
    """B33b: realized metrics on the test recordings of the sub-block rule (V3a) for each gap."""
    rows = []
    for g in gaps:
        units = units_with_gap(P["slices"], g)
        for al in alphas:
            rows.append(dict(run=run, gap=g, alpha=al, n_units=len(units), **evaluate(P, units, P["test_units"], al, "V3a")))
    return rows


def identity_day_gap(P, run, alphas=(0.08, 0.10)):
    """Registered configuration: V3a on all validation recordings (tier record) and on sub-blocks g = 15 and 10 (alpha 0.04)."""
    ft = np.concatenate([T.unit_frames(u) for u in P["test_units"]])
    out = []
    for tier, units, al in [("record", list(P["slices"]), a) for a in alphas] + [("sub15", units_with_gap(P["slices"], 15), 0.04),
                                                                                 ("sub10", units_with_gap(P["slices"], 10), 0.04)]:
        g = C.crc_select_threshold(unit_mats(P, units, "V3a"), T.GRID, al)
        k = T.gamma_index(g)
        out.append(dict(run=run, tier=tier, alpha=al, variant="V3a", own_loss=float(P["cur"]["V3a"][ft, k].mean()), pfa_roi=float(np.nanmean(P["cur"]["fa_roi"][ft, k]))))
    return out


def make_transform(kind, z, y):
    """Score transform fitted on the frames (z, y): temperature by range band (B33c) or local temperature scaling, 6 epochs, seed 2026 (B35b)."""
    return L.temp_range_fn(z, y) if kind == "temp" else L.lts_fn(z, y, epochs=6, seed=2026)


def tempsplit_rows(run, n_splits=N_TEMP_SPLITS, seed=SEED, kind="temp"):
    """B33c / B35b: transform fitted on S (6 recordings) or on C (12), uniform-loss CRC on C, evaluation on the test recordings."""
    z = np.asarray(np.load(f"{run}/val_logits.npy", mmap_mode="r"), np.float32)
    y = np.asarray(np.load(f"{run}/val_labels.npy", mmap_mode="r"))
    plain = load_P(run, ["V1"])
    R = len(plain["slices"])
    rng = np.random.default_rng(seed)
    rows = []
    for sp in range(n_splits):
        perm = rng.permutation(R)
        sel = sorted(perm[:6]); cal = sorted(perm[6:])
        sel_u, cal_u = [plain["slices"][r] for r in sel], [plain["slices"][r] for r in cal]
        variants = {"none": plain}
        for name, fit_units in (("fit_separate", sel_u), ("fit_same", cal_u)):
            fr = np.concatenate([T.unit_frames(u) for u in fit_units])
            variants[name] = load_P(run, ["V1"], score_fn=make_transform(kind, z[fr], y[fr]))
        for name, Pv in variants.items():
            for al in ALPHAS_TEMP:
                rows.append(dict(run=run, split=sp, variant=name, alpha=al, n_cal=len(cal_u), **evaluate(Pv, [Pv["slices"][r] for r in cal], Pv["test_units"], al, "V1")))
    return rows


def identity_temp(run, kind="temp"):
    """Temperature fitted and calibrated on all 18 validation recordings: the registered G1 row (record tier, alpha 0.08) and the V1 row of TN2."""
    z = np.asarray(np.load(f"{run}/val_logits.npy", mmap_mode="r"), np.float32)
    y = np.asarray(np.load(f"{run}/val_labels.npy", mmap_mode="r"))
    out = []
    reg_name = "temp_range_crc" if kind == "temp" else "lts_crc"
    for name, fn in (("none", None), (reg_name, make_transform(kind, z, y))):
        Pv = load_P(run, ["V1"], score_fn=fn)
        ft = np.concatenate([T.unit_frames(u) for u in Pv["test_units"]])
        g = C.crc_select_threshold(unit_mats(Pv, list(Pv["slices"]), "V1"), T.GRID, 0.08)
        k = T.gamma_index(g)
        out.append(dict(run=run, variant=name, alpha=0.08, own_loss=float(Pv["cur"]["V1"][ft, k].mean()), pfa_roi=float(np.nanmean(Pv["cur"]["fa_roi"][ft, k])),
                        pm_roi=float(np.nanmean(Pv["cur"]["miss_roi"][ft, k]))))
    return out


def check_identity(ident, registered):
    """Compare with the registered rows (TN2 for V3a and V1, G1/LTS file for the temperature); returns the number of rows compared."""
    n = 0
    for r in ident:
        if "tier" in r:
            keyset = [x for x in registered if x["run"] == r["run"] and x["tier"] == r["tier"] and x["variant"] == r["variant"]
                      and abs(float(x["alpha"]) - r["alpha"]) < 1e-9 and str(x["split"]) == "0"]
            cols = ("own_loss", "pfa_roi")
        else:
            keyset = [x for x in registered if x["run"] == r["run"] and x["tier"] == "record" and x["variant"] == r["variant"]
                      and abs(float(x["alpha"]) - r["alpha"]) < 1e-9 and str(x["split"]) == "0"]
            cols = ("pfa_roi", "pm_roi") if r["variant"] != "none" else ("own_loss", "pfa_roi")
        if len(keyset) != 1:
            raise SystemExit(f"identity check: {len(keyset)} registered rows for {r}")
        for c in cols:
            if abs(float(keyset[0][c]) - r[c]) > 1e-9:
                raise SystemExit(f"identity check failed for {r['run']} {r.get('tier', r['variant'])} {c}: {keyset[0][c]} against {r[c]}")
        n += 1
    if n == 0:
        raise SystemExit("identity check: nothing to compare")
    return n


def summarise(rows, analysis):
    """Mean over networks of the per-network mean over splits, per cell of the design."""
    keys = {"day": ("direction", "kind", "alpha", "variant"), "gap": ("gap", "alpha"), "tempsplit": ("variant", "alpha"), "ltssplit": ("variant", "alpha")}[analysis]
    cols = ("own_ratio_rec", "own_ratio_pooled", "pm_ratio", "pfa", "feasible", "n_units", "n_cal", "n_test")
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), {}).setdefault(r["run"], []).append(r)
    out = []
    for key, by_run in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        d = dict(zip(keys, key)); d["networks"] = len(by_run)
        for c in cols:
            vals = [np.mean([float(x[c]) for x in rs]) for rs in by_run.values() if c in rs[0]]
            if vals:
                d[c] = float(np.mean(vals))
        d["own_rec_max_network"] = float(max(np.mean([float(x["own_ratio_rec"]) for x in rs]) for rs in by_run.values()))
        d["own_rec_networks_over_1"] = int(sum(np.mean([float(x["own_ratio_rec"]) for x in rs]) > 1 + 1e-12 for rs in by_run.values()))
        out.append(d)
    return out


def registered_for(analysis, rows_path, lts_path):
    """Registered rows that the identity check of the analysis compares with."""
    reg = list(csv.DictReader(open(rows_path)))
    if analysis in ("tempsplit", "ltssplit"):
        reg_name = "temp_range_crc" if analysis == "tempsplit" else "lts_crc"
        reg = [dict(x, variant={"V1": "none"}.get(x["variant"], x["variant"])) for x in reg if x["variant"] == "V1"] + \
              [dict(x) for x in csv.DictReader(open(lts_path)) if x["variant"] == reg_name]
    return reg


def work(args):
    """One network; the identity check runs first, so that a mismatch stops the run before the long computation."""
    analysis, run, reg = args
    t0 = time.time()
    if analysis in ("tempsplit", "ltssplit"):
        kind = "temp" if analysis == "tempsplit" else "lts"
        ident = identity_temp(run, kind)
        check_identity(ident, reg)
        rows = tempsplit_rows(run, kind=kind)
    else:
        P = load_P(run, ["V3a", "V1"])
        ident = identity_day_gap(P, run)
        check_identity(ident, reg)
        rows = day_rows(P, run) if analysis == "day" else gap_rows(P, run)
    print(f"{analysis} {run}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    return rows, ident


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--analysis", required=True, choices=["day", "gap", "tempsplit", "ltssplit"]); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--registered_rows", required=True); ap.add_argument("--registered_lts_rows", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True); ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    reg = registered_for(a.analysis, a.registered_rows, a.registered_lts_rows)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(a.analysis, r, reg) for r in a.runs]))
    rows = [r for rr, _ in res for r in rr]
    ident = [r for _, i in res for r in i]
    print("identity check passed for", check_identity(ident, reg), "rows", flush=True)
    RR.write_new(f"{a.out}/{a.analysis}_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/{a.analysis}_summary_{ts}.csv", summarise(rows, a.analysis))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
