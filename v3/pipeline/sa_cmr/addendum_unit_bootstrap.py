"""Per-recording losses of the registered RADIal unit rules and their two-level bootstrap intervals (addendum B12).

Purpose : the registered analysis plan lists two-level percentile bootstrap intervals (seeds, then test recordings) and paired
          permutation tests; the registered run kept only the mean over recordings. This recomputes, for every network, the loss of
          every test recording at the threshold of each unit rule and summarizes them with sa_cmr_stats.
Losses  : V1 (uniform ROI loss) for the unit rules frame, block20, sub15, sub10, record of Exp3; V3a (safe loss) for the rules
          record and sub15 (the proposed rule). Thresholds are chosen exactly as in registered_radial_tn3_tn5.tn3_rows.
Input   : --runs RADIal run folders (val and test logits), --freeze_tag, --out; optional --tn3_summary (the registered
          tn3_summary csv) for the identity check: the mean over recordings must equal its mean_unit_loss for every V1 row.
Output  : unit_losses_<ts>.csv (one row per network, loss, rule, alpha, test recording) and unit_bootstrap_<ts>.csv (interval of
          loss/alpha per loss, rule, alpha; paired comparison of the frame rule with the record rule, with Holm adjustment).
Run     : python addendum_unit_bootstrap.py --runs RUN [RUN ...] --out DIR --freeze_tag TAG [--jobs 5] [--tn3_summary CSV]
"""
import argparse
import csv
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

import baselines_g1_g2 as B
import registered_radial as RR
import registered_radial_tn3_tn5 as TN
import sa_cmr_stats as ST
import tn1_tn2_radial_val as T

V1_RULES = TN.RULES
V3A_RULES = ("record", "sub15")


def unit_losses(curves, calib_units, test_units, alpha):
    """Threshold index k and feasibility from the calibration units (mean loss curve per unit), then the mean loss of every test
    unit at k. `curves` has one row per frame and one column per grid threshold."""
    mat = np.stack([curves[a:b].mean(0) for a, b in calib_units])
    k, ok = B.crc_k(mat, alpha)
    return k, ok, np.array([curves[T.unit_frames(u), k].mean() for u in test_units])


def net_rows(P, run, alphas):
    """Rows of one network: loss, rule, alpha, threshold index, feasibility, test recording, id, loss of that recording."""
    out = []
    ids = [P["ids"][int(T.unit_frames(u)[0])] for u in P["test_units"]]
    for loss, rules in (("V1", V1_RULES), ("V3a", V3A_RULES)):
        for rule in rules:
            units = TN.tn3_rule_units(P, rule)
            for al in alphas:
                k, ok, per = unit_losses(P["cur"][loss], units, P["test_units"], al)
                for j, v in enumerate(per):
                    out.append(dict(run=run, loss=loss, rule=rule, alpha=al, k=k, feasible=int(ok), unit=j, unit_id=ids[j], unit_loss=float(v)))
    return out


def check_against_summary(rows, tn3_rows, tol=1e-9):
    """The mean over recordings of the V1 rows must equal mean_unit_loss of the registered summary (same network, rule, alpha)."""
    got = defaultdict(list)
    for r in rows:
        if r["loss"] == "V1":
            got[(r["run"], r["rule"], float(r["alpha"]))].append(float(r["unit_loss"]))
    bad = []
    for r in tn3_rows:
        key = (r["run"], r["rule"], float(r["alpha"]))
        if key in got and abs(float(np.mean(got[key])) - float(r["mean_unit_loss"])) > tol:
            bad.append(key)
    if bad:
        raise SystemExit(f"{len(bad)} rows differ from the registered summary, first {bad[0]}")
    return len(got)


def matrices(rows):
    """{(loss, rule, alpha): (nets x recordings matrix of loss / alpha, recording ids)} over the feasible rows."""
    g = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if int(r["feasible"]):
            g[(r["loss"], r["rule"], float(r["alpha"]))][r["run"]][r["unit_id"]] = float(r["unit_loss"]) / float(r["alpha"])
    out = {}
    for key, nets in g.items():
        ids = sorted(next(iter(nets.values())))
        assert all(sorted(v) == ids for v in nets.values()), f"networks differ in test recordings for {key}"
        out[key] = (np.array([[nets[n][i] for i in ids] for n in sorted(nets)]), ids)
    return out


def summarize(rows, n_boot=2000, seed=2026):
    """Interval of loss/alpha (two-level percentile bootstrap: networks, then recordings) per loss, rule, alpha, and the paired
    comparison frame minus record on the V1 loss (permutation test over recordings, Holm over the alphas)."""
    mats = matrices(rows)
    out = []
    for (loss, rule, al), (M, ids) in sorted(mats.items()):
        m, lo, hi = ST.two_level_percentile_ci(M, n_boot=n_boot, seed=seed)
        out.append(dict(kind="interval", loss=loss, rule=rule, alpha=al, n_nets=M.shape[0], n_units=M.shape[1], mean_ratio=m, ci_low=lo, ci_high=hi,
                        nets_above_1=int((M.mean(1) > 1 + 1e-12).sum()), p_value="", p_holm=""))
    comp = []
    for (loss, rule, al), (M, ids) in sorted(mats.items()):
        if loss == "V1" and rule == "frame" and ("V1", "record", al) in mats:
            R, rid = mats[("V1", "record", al)]
            assert ids == rid
            D = M - R
            m, lo, hi = ST.two_level_percentile_ci(D, n_boot=n_boot, seed=seed)
            t = ST.paired_permutation(M.mean(0), R.mean(0), seed=seed)
            comp.append(dict(kind="frame_minus_record", loss="V1", rule="frame-record", alpha=al, n_nets=M.shape[0], n_units=M.shape[1], mean_ratio=m,
                             ci_low=lo, ci_high=hi, nets_above_1="", p_value=t["p_value"], p_holm=""))
    for r, p in zip(comp, ST.holm([r["p_value"] for r in comp])):
        r["p_holm"] = p
    return out + comp


def work(args):
    run, alphas = args
    t0 = time.time()
    P = RR.concat_parts(T.prep_run(run, {}, part="val"), T.prep_run(run, {}, part="test"))
    rows = net_rows(P, run, alphas)
    print(f"{run}: {time.time() - t0:.0f} s", flush=True)
    return rows


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--jobs", type=int, default=5); ap.add_argument("--tn3_summary", default=None)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    c = yaml.safe_load(open(os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")))["radial"]
    alphas = sorted(set(c["alpha_safe_abs_record"]) | set(c["subblock_primary"]["alpha_safe_abs"]) | set(c["subblock_sensitivity"]["alpha_safe_abs"]))
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r, alphas) for r in a.runs]))
    rows = [r for rr in res for r in rr]
    RR.write_new(f"{a.out}/unit_losses_{ts}.csv", rows)
    if a.tn3_summary:
        print("identity check passed for", check_against_summary(rows, read_csv(a.tn3_summary)), "run-rule-alpha cells", flush=True)
    RR.write_new(f"{a.out}/unit_bootstrap_{ts}.csv", summarize(rows))


if __name__ == "__main__":
    main()
