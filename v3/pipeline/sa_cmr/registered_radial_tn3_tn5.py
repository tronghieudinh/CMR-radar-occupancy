"""Registered evaluation on RADIal, TN3 (units and the realised risk) and TN5 (corridor planning): calibrate on val, evaluate on test.

TN3     : for the rules that use the uniform ROI loss V1 (CRC on frames, on 20-frame blocks, on gapped sub-blocks with g = 15 and
          g = 10, and on whole recordings) the threshold comes from the validation units at every registered alpha; on every test
          recording we compute the realised loss, then the mean over recordings, its excess over alpha, and the share of test
          recordings whose loss exceeds alpha. Output tn3_summary_*.csv (one row per network, rule, alpha).
TN5     : the six planning methods of Table VI on the Cartesian grid: thresholds from the val recordings (units = recordings, or
          frames), outcomes on all test frames; scene x0 9 m, stopping distance 25 m, half-width 3 m (registered), A* planner (the
          lattice is optional). Output g4_x0_<x0>_D<d>_W<w>_summary_*.csv and rows.
Guard   : refuses to run without the freeze tag; new time-stamped files only.
Cost    : TN5 plans every frame at every threshold (about 0.8 core-seconds per frame and planner): 3 325 frames per network, run
          in chunks over --jobs processes. --stride keeps every n-th frame (tests only; the registered value is 1).
Run     : python registered_radial_tn3_tn5.py --runs RUN [RUN ...] --out DIR --freeze_tag TAG [--jobs 18] [--skip_tn5]
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

import baselines_g1_g2 as B
import g4_planning as G4
import registered_radial as RR
import tn1_tn2_radial_val as T

RULES = ("frame", "block20", "sub15", "sub10", "record")


def tn3_rule_units(P, rule):
    """Calibration units (index ranges in P) of a TN3 rule, from the val recordings P['slices']."""
    sl = P["slices"]
    if rule == "frame":
        return [(i, i + 1) for a, b in sl for i in range(a, b)]
    if rule == "block20":
        import sa_cmr_core as C
        return [(sl[r][0] + a, sl[r][0] + b) for r, a, b in C.build_gapped_subblocks([e - s for s, e in sl], T.SUB_L, 0, None) if b - a == T.SUB_L]
    return T.make_units(sl, rule)


def tn3_rows(P, run, alphas):
    """One row per rule and alpha: threshold from the val units, realised loss on every test recording (loss V1)."""
    v1 = P["cur"]["V1"]
    out = []
    for rule in RULES:
        units = tn3_rule_units(P, rule)
        mat = np.stack([v1[a:b].mean(0) for a, b in units])
        for al in alphas:
            k, ok = B.crc_k(mat, al)
            per = np.array([v1[T.unit_frames(u), k].mean() for u in P["test_units"]])
            out.append(dict(run=run, rule=rule, alpha=al, k=k, feasible=int(ok), n_units=len(units), n_test_units=len(per),
                            mean_unit_loss=float(per.mean()), excess=float(per.mean() - al),
                            unit_violation_rate=float(np.mean(per > al + 1e-12)), run_violation=int(per.mean() > al + 1e-12)))
    return out


def plan_chunk(args):
    run, part, idx, scene, planners = args
    return G4.plan_frames(run, part, idx, scene, "radial", planners)


def tn5_rows(run, P, arrays, alphas, delta, planners):
    """TN5 rows of one network from the planning arrays of the val frames followed by the test frames (same order as P)."""
    for k, a in zip(("kH", "kK", "kKG", "found", "coll"), arrays):
        P[k] = a
    P["planners"] = planners
    fe = np.concatenate([T.unit_frames(u) for u in P["test_units"]])
    rows = []
    rows += G4.select_rows(P, run, 0, T.make_units(P["slices"], "record"), fe, "record", alphas, delta, planners)
    rows += G4.select_rows(P, run, 0, [(i, i + 1) for a, b in P["slices"] for i in range(a, b)], fe, "frame", alphas, delta, planners)
    return rows


def work(args):
    run, alphas_tn3, alphas_c, delta, scene, planners, stride, do_tn5, jobs = args
    t0 = time.time()
    P = RR.concat_parts(T.prep_run(run, {}, part="val"), T.prep_run(run, {}, part="test"))
    rows3 = tn3_rows(P, run, alphas_tn3)
    rows5 = []
    if do_tn5:
        n_val = max(b for _, b in P["slices"])
        n_all = len(P["ids"])
        parts = [("val", np.arange(0, n_val, stride)), ("test", np.arange(0, n_all - n_val, stride))]
        jobs_l = []
        for part, idx in parts:
            for chunk in np.array_split(idx, max(1, min(jobs, len(idx)))):
                if len(chunk):
                    jobs_l.append((run, part, chunk, scene, planners))
        if jobs > 1:
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                res = list(ex.map(plan_chunk, jobs_l))
        else:
            res = [plan_chunk(j) for j in jobs_l]
        arrays = [np.concatenate([r[i] for r in res]) for i in range(5)]
        # keep only the sampled frames: P is restricted to them so that the arrays and the curves align
        keep = np.concatenate([parts[0][1], n_val + parts[1][1]])
        Ps = subset_frames(P, keep, n_val, stride)
        rows5 = tn5_rows(run, Ps, arrays, alphas_c, delta, planners)
    print(f"{run}: {time.time() - t0:.0f} s", flush=True)
    return rows3, rows5


def subset_frames(P, keep, n_val, stride):
    """P restricted to the frames `keep` (sorted global indices); slices and test units are mapped to the new positions."""
    pos = -np.ones(len(P["ids"]), int)
    pos[keep] = np.arange(len(keep))
    def remap(unit):
        parts = [unit] if isinstance(unit[0], (int, np.integer)) else unit
        out = []
        for a, b in parts:
            sel = pos[a:b][pos[a:b] >= 0]
            if len(sel):
                out.append((int(sel.min()), int(sel.max()) + 1))
        return out
    slices = [u[0] for u in (remap(s) for s in P["slices"]) if u]
    tests = [u for u in (remap(g) for g in P["test_units"]) if u]
    return dict(ids=[P["ids"][i] for i in keep], cur={k: v[keep] for k, v in P["cur"].items()}, slices=slices, test_units=tests)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--jobs", type=int, default=18); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--d_stop", type=float, default=25.0); ap.add_argument("--half", type=float, default=3.0)
    ap.add_argument("--planners", nargs="+", default=["astar"]); ap.add_argument("--skip_tn5", action="store_true")
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    c = yaml.safe_load(open(os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")))
    r = c["radial"]
    alphas_tn3 = sorted(set(r["alpha_safe_abs_record"]) | set(r["subblock_primary"]["alpha_safe_abs"]) | set(r["subblock_sensitivity"]["alpha_safe_abs"]))
    alphas_c, delta = c["corridor_tn5"]["alpha_c_list"], c["corridor_tn5"]["ltt_delta"]
    x0 = c["corridor_tn5"]["radial"]["x0_m"]
    scene, planners = (x0, a.d_stop, a.half), tuple(a.planners)
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    rows3, rows5 = [], []
    for run in a.runs:                      # networks one after another: each uses all processes for its planning
        r3, r5 = work((run, alphas_tn3, alphas_c, delta, scene, planners, a.stride, not a.skip_tn5, a.jobs))
        rows3 += r3; rows5 += r5
    RR.write_new(f"{a.out}/tn3_summary_{ts}.csv", rows3)
    if rows5:
        tag = f"x0_{x0:g}_D{a.d_stop:g}_W{a.half:g}"
        RR.write_new(f"{a.out}/g4_{tag}_rows_{ts}.csv", rows5)
        RR.write_new(f"{a.out}/g4_{tag}_summary_{ts}.csv", G4.summarise(rows5))
    print(f"TN3 {len(rows3)} rows, TN5 {len(rows5)} rows written to {a.out}")


if __name__ == "__main__":
    main()
