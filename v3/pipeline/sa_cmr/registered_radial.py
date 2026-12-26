"""Registered evaluation on RADIal: calibrate on the whole validation split, evaluate once on the locked test split.

Purpose : the one-time measurement of design v3 (TN1, TN2, TN3 and the G1/G2 baselines): thresholds are learned on all 18 validation
          recordings (tier 1: recordings; tier 2: gapped sub-blocks) and applied to the 16 test recordings. Nothing is tuned on test.
Guard   : refuses to run unless a git tag marks the freeze and the registered files are unchanged since that tag
          (`check_freeze`); tests call the functions directly with a temporary repository.
Input   : run folders (val and test parts: logits, labels, frame ids), the labels csv with the vehicles, the registered
          configuration `v3/plan/config_prereg.yaml` (targets), the freeze tag.
Output  : in --out (never overwritten, time-stamped): tn2_rows_*.csv and tn2_summary_*.csv (V0-V4), g1g2_rows_*.csv and
          g1g2_summary_*.csv (G1, G2); one row per (run, tier, alpha, variant) because there is one evaluation, with the realised
          metrics of the test recordings. Table builders (make_numbers.py, make_figures.py) read the summaries.
Run     : python registered_radial.py --runs RUN [RUN ...] --labels_csv L --out DIR --freeze_tag v3-freeze --jobs 5
Scored : OS-CFAR, temperature by range band and LTS change the score map; the band temperatures and the LTS network are fitted on all
          validation frames, then the same map is applied to the test frames (`evaluate_scored`); outputs os_cfar_*.csv and lts_*.csv.
"""
import argparse
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

import baseline_lts as L
import baseline_os_cfar as O
import baselines_g1_g2 as B
import tn1_tn2_radial_val as T

REGISTERED_FILES = ["v3/plan/DESIGN_TN1_TN6.md", "v3/plan/config_prereg.yaml", "v3/plan/sa_cmr_core.py", "v3/pipeline/sa_cmr/sa_cmr_pipeline.py"]


def check_freeze(tag, files, repo):
    """Raise unless `tag` exists in the repository and every file in `files` equals its version at the tag."""
    def git(*a):
        return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True)
    if git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}").returncode != 0:
        raise SystemExit(f"freeze tag {tag!r} does not exist: the test split stays locked until the design is frozen")
    changed = [f for f in files if git("diff", "--quiet", tag, "--", f).returncode != 0]
    if changed:
        raise SystemExit(f"registered files changed since {tag}: {changed}")


def load_targets(config_path):
    """Registered alphas per tier from the configuration: {'record': [...], 'sub15': [...], 'sub10': [...]}, alpha_veh list."""
    r = yaml.safe_load(open(config_path))["radial"]
    return ({"record": r["alpha_safe_abs_record"], "sub15": r["subblock_primary"]["alpha_safe_abs"],
             "sub10": r["subblock_sensitivity"]["alpha_safe_abs"]}, r["alpha_veh_abs"])


def concat_parts(Pv, Pt):
    """One P holding the validation frames first and the test frames after them (indices of the test part shifted by the number of
    validation frames), with P["slices"] the validation recordings and P["test_units"] the test recordings (lists of segments)."""
    n = len(Pv["ids"])
    P = dict(ids=Pv["ids"] + Pt["ids"], slices=Pv["slices"],
             cur={k: np.concatenate([Pv["cur"][k], Pt["cur"][k]]) for k in Pv["cur"]},
             extra={k: np.concatenate([Pv["extra"][k], Pt["extra"][k]]) for k in Pv["extra"]},
             cnt={k: np.concatenate([Pv["cnt"][k], Pt["cnt"][k]]) for k in Pv["cnt"]},
             v_frame=np.concatenate([Pv["v_frame"], Pt["v_frame"] + n]), v_score=np.concatenate([Pv["v_score"], Pt["v_score"]]),
             v_in=np.concatenate([Pv["v_in"], Pt["v_in"]]), v_row=np.concatenate([Pv["v_row"], Pt["v_row"]]))
    P["test_units"] = [[(a + n, b + n) for a, b in g] for g in Pt["groups"]]
    return P


def evaluate_run(run, veh, alphas, alpha_vehs):
    """Calibrate on val, evaluate on test: (TN2 rows, G1/G2 rows) of one network."""
    P = concat_parts(T.prep_run(run, veh, part="val"), T.prep_run(run, veh, part="test"))
    rows = T.eval_split(P, run, 0, P["slices"], P["test_units"], alphas, alpha_vehs)
    base_alphas = {k: alphas[k] for k in ("record", "sub15")}
    return rows, B.baseline_split(P, run, 0, P["slices"], P["test_units"], base_alphas)


def evaluate_scored(run, veh, alphas, lts_epochs=6, lts_seed=2026, with_lts=True):
    """OS-CFAR, temperature by band and LTS (G1): ({'os_cfar_logit': rows}, {'temp_range_crc': rows, 'lts_crc': rows})."""
    base_alphas = {k: alphas[k] for k in ("record", "sub15")}
    z = np.asarray(np.load(f"{run}/val_logits.npy", mmap_mode="r"), np.float32)
    y = np.asarray(np.load(f"{run}/val_labels.npy", mmap_mode="r"))
    fns = {"os_cfar_logit": lambda: O.os_cfar_scores, "temp_range_crc": lambda: L.temp_range_fn(z, y)}
    if with_lts:
        fns["lts_crc"] = lambda: L.lts_fn(z, y, epochs=lts_epochs, seed=lts_seed)
    out = {}
    for name, make in fns.items():
        fn = make()
        P = concat_parts(T.prep_run(run, veh, score_fn=fn, part="val"), T.prep_run(run, veh, score_fn=fn, part="test"))
        out[name] = L.crc_rows_units(P, run, 0, P["slices"], P["test_units"], base_alphas, name)
    return {"os_cfar_logit": out["os_cfar_logit"]}, {k: v for k, v in out.items() if k != "os_cfar_logit"}


def work(args):
    run, labels_csv, alphas, alpha_vehs, with_lts = args
    t0 = time.time()
    veh = T.read_vehicles(labels_csv)
    tn2, g12 = evaluate_run(run, veh, alphas, alpha_vehs)
    os_rows, lts_rows = evaluate_scored(run, veh, alphas, with_lts=with_lts)
    out = (tn2, g12, [r for v in os_rows.values() for r in v], [r for v in lts_rows.values() for r in v])
    print(f"{run}: {time.time() - t0:.0f} s", flush=True)
    return out


def write_new(path, rows):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; registered results are never overwritten")
    T.write_csv(path, rows)


def save_results(res, out, ts, prefix=""):
    """Write the time-stamped row and summary files of the per-run results `res` (as returned by `work`) to `out`; the file names
    start with `prefix`. Returns (number of TN2 rows, number of G1/G2 rows, P2.1 violations)."""
    tn2 = [r for x in res for r in x[0]]; g12 = [r for x in res for r in x[1]]
    osr = [r for x in res for r in x[2]]; ltr = [r for x in res for r in x[3]]
    write_new(f"{out}/{prefix}tn2_rows_{ts}.csv", tn2)
    summ, bad = T.summarise(tn2)
    write_new(f"{out}/{prefix}tn2_summary_{ts}.csv", summ)
    write_new(f"{out}/{prefix}g1g2_rows_{ts}.csv", g12)
    gs, _ = T.summarise(g12)
    grp = {(r["variant"], r["tier"]): r["group"] for r in g12}
    for s_ in gs:
        s_["group"] = grp[(s_["variant"], s_["tier"])]
    write_new(f"{out}/{prefix}g1g2_summary_{ts}.csv", gs)
    for stem, rows_ in (("os_cfar", osr), ("lts", ltr)):
        if rows_:
            write_new(f"{out}/{prefix}{stem}_rows_{ts}.csv", rows_)
            ss, _ = T.summarise(rows_)
            for s_ in ss:
                s_["group"] = "G1"
            write_new(f"{out}/{prefix}{stem}_summary_{ts}.csv", ss)
    return len(tn2), len(g12), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    ap.add_argument("--config", default=None); ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--no_lts", action="store_true", help="skip the LTS network (needs PyTorch)")
    a = ap.parse_args()
    check_freeze(a.freeze_tag, REGISTERED_FILES, a.repo)
    alphas, alpha_vehs = load_targets(a.config or os.path.join(a.repo, "v3", "plan", "config_prereg.yaml"))
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r, a.labels_csv, alphas, alpha_vehs, not a.no_lts) for r in a.runs]))
    n_tn2, n_g12, bad = save_results(res, a.out, ts)
    print(f"TN2: {n_tn2} rows (P2.1 violations: {bad}); G1/G2: {n_g12} rows; written to {a.out}")


if __name__ == "__main__":
    main()
