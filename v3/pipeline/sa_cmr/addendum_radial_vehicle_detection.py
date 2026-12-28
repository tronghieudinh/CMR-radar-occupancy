"""Vehicle detection by range and by window coverage on RADIal (addendum B35a).

Purpose : the vehicle loss of the paper calls a vehicle detected if at least one cell of its 5 x 5 window reaches the threshold (maximum rule).
          This script reports, at the thresholds of the registered run, how that maximum rule relates to stricter definitions based on the
          share of the window that the mask declares, and how the miss rate depends on the range of the vehicle. Vehicles are annotated as
          single radar points with a window around them, so there is no box and no IoU.
Rules   : V3a (safe loss, alpha 0.08) and V4 (V3a and the vehicle branch, alpha_veh 0.10); recording tier; thresholds calibrated on the 18
          validation recordings; vehicles of the 16 test recordings (within 50 m).
Measures: per rule and range band (all, 0-15, 15-30, 30-50 m): number of vehicles, miss under the maximum rule (no cell of the window is
          declared), miss under 25% and 50% coverage (fewer than 25% or 50% of the window cells declared), and the mean coverage.
Identity: the miss under the maximum rule over all vehicles equals the registered `veh_miss_pooled` of V3a and V4 (1e-9).
Input   : --runs, --labels_csv, --registered_rows (TN2 rows), --out, --freeze_tag.
Output  : vehicles_rows_<ts>.csv (one row per network, rule and band) and vehicles_summary_<ts>.csv (mean over networks).
Run     : python addendum_radial_vehicle_detection.py --runs RUN [RUN ...] --labels_csv L --registered_rows CSV --out DIR --freeze_tag TAG
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import registered_radial as RR
import sa_cmr_core as C
import tn1_tn2_radial_val as T

BANDS = {"all": (0.0, np.inf), "0-15": (0.0, 15.0), "15-30": (15.0, 30.0), "30-50": (30.0, np.inf)}   # the last row of the 50 m region has its center at 50.07 m, so the upper bound is open
ALPHA, ALPHA_VEH = 0.08, 0.10
COVERAGES = (0.25, 0.5)


def window_values(s, r, c, window=5):
    """Scores of the cells of the window around cell (r, c), clipped at the border of the grid (as sa_cmr_core.extract_vehicle_max_scores)."""
    half = window // 2
    H, W = s.shape
    return s[max(0, r - half):min(H, r + half + 1), max(0, c - half):min(W, c + half + 1)].ravel()


def vehicle_table(logits, ids, veh_cells, frames, k_by_rule):
    """One record per vehicle of the given frames: frame id, range (m), and for each rule the maximum score, coverage (share of declared cells)."""
    recs = []
    for i in frames:
        for (r, c) in veh_cells.get(ids[i], []):
            w = window_values(np.asarray(logits[i], np.float64), r, c)
            rec = dict(frame=ids[i], range_m=float(T.RANGE_M[r]), max_score=float(w.max()))
            for rule, k in k_by_rule.items():
                rec[f"cov_{rule}"] = float(np.mean(w >= T.GRID[k]))
                rec[f"hit_{rule}"] = bool(w.max() >= T.GRID[k])
            recs.append(rec)
    return recs


def band_rows(recs, run, rule):
    """Aggregate the vehicle records of one rule over the range bands."""
    rows = []
    for name, (lo, hi) in BANDS.items():
        sel = [r for r in recs if lo <= r["range_m"] < hi]
        if not sel:
            continue
        cov = np.array([r[f"cov_{rule}"] for r in sel])
        row = dict(run=run, rule=rule, band=name, n_vehicles=len(sel), miss_max=float(1.0 - np.mean([r[f"hit_{rule}"] for r in sel])),
                   mean_coverage=float(cov.mean()))
        for q in COVERAGES:
            row[f"miss_cov{int(q * 100)}"] = float(np.mean(cov < q))
        rows.append(row)
    return rows


def network_rows(run, labels_csv):
    """Rows of one network: both rules, all range bands."""
    T.VARIANTS.clear()
    T.VARIANTS.update({"V3a": dict(T.MAIN_VARIANTS["V3a"])})
    veh = T.read_vehicles(labels_csv)
    P = RR.concat_parts(T.prep_run(run, veh, part="val"), T.prep_run(run, veh, part="test"))
    units = list(P["slices"])
    g_safe = C.crc_select_threshold(np.stack([P["cur"]["V3a"][T.unit_frames(u)].mean(0) for u in units]), T.GRID, ALPHA)
    g_veh = C.crc_select_threshold(T.veh_unit_curves(P, units), T.GRID, ALPHA_VEH)
    k_by_rule = {"V3a": T.gamma_index(g_safe), "V4": T.gamma_index(min(g_safe, g_veh))}
    test_logits = np.load(f"{run}/test_logits.npy", mmap_mode="r")
    test_ids = [l.strip() for l in open(f"{run}/frame_ids_test.txt") if l.strip()]
    recs = vehicle_table(test_logits, test_ids, veh, range(len(test_ids)), k_by_rule)
    rows = [r for rule in k_by_rule for r in band_rows(recs, run, rule)]
    return rows


def check_identity(rows, registered):
    """The maximum-rule miss over all vehicles must equal the registered pooled vehicle miss of V3a and V4 (record tier, alpha 0.08)."""
    n = 0
    for r in rows:
        if r["band"] != "all":
            continue
        sel = [x for x in registered if x["run"] == r["run"] and x["tier"] == "record" and abs(float(x["alpha"]) - ALPHA) < 1e-9 and x["variant"] == r["rule"]
               and str(x["split"]) == "0" and (r["rule"] != "V4" or abs(float(x["alpha_veh"] or -1) - ALPHA_VEH) < 1e-9)]
        if len(sel) != 1:
            raise SystemExit(f"identity check: {len(sel)} registered rows for {r['run']} {r['rule']}")
        if abs(float(sel[0]["veh_miss_pooled"]) - r["miss_max"]) > 1e-9:
            raise SystemExit(f"identity check failed for {r['run']} {r['rule']}: {sel[0]['veh_miss_pooled']} against {r['miss_max']}")
        n += 1
    if n == 0:
        raise SystemExit("identity check: nothing to compare")
    return n


def summarise(rows):
    out = []
    for key in sorted({(r["rule"], r["band"]) for r in rows}):
        rs = [r for r in rows if (r["rule"], r["band"]) == key]
        d = dict(rule=key[0], band=key[1], networks=len(rs))
        for c in ("n_vehicles", "miss_max", "miss_cov25", "miss_cov50", "mean_coverage"):
            d[c] = float(np.mean([r[c] for r in rs]))
        out.append(d)
    return out


def work(args):
    run, labels_csv = args
    t0 = time.time()
    rows = network_rows(run, labels_csv)
    print(f"{run}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--labels_csv", required=True); ap.add_argument("--registered_rows", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True); ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r, a.labels_csv) for r in a.runs]))
    rows = [r for rr in res for r in rr]
    print("identity check passed for", check_identity(rows, list(csv.DictReader(open(a.registered_rows)))), "rows", flush=True)
    RR.write_new(f"{a.out}/vehicles_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/vehicles_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
