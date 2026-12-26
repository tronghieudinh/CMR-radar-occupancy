"""Integrity check of the leave-one-drive-out exports on the extra drives.

Purpose : verify every logit file written by run_lodo_export_new_drives_20261224.sh before the registered run uses it.
Input   : the export root with layout <held_out>/<batch>/<drive>/seed<s>/{test_logits,test_labels,test_speed}.npy and
          frame_ids_test.txt; the expected numbers of held-out drives, extra drives, and seeds.
Output  : one CSV row per (held_out, drive, seed) with the checks below, a list of problems on stdout, exit code 1 if any.
Checks  : float32 logits of shape [N,H,W] with N equal to the number of frame ids, labels and speed; all values finite;
          not constant; frame ids belong to the drive; N and labels identical for every network and seed (they depend
          only on the drive); logits differ between seeds and between held-out networks (no copied export).
Run     : python check_lodo_new_exports.py ROOT --held 10 --drives 24 --seeds 5 --out FILE.csv [--jobs 8]
"""
import argparse
import csv
import glob
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CHUNK = 64


def check_file(path):
    """Checks of one seed directory; returns a dict with the numbers and a list of problems."""
    d = os.path.dirname(path)
    prob = []
    lg = np.load(os.path.join(d, "test_logits.npy"), mmap_mode="r")
    lab = np.load(os.path.join(d, "test_labels.npy"), mmap_mode="r")
    sp = np.load(os.path.join(d, "test_speed.npy"), mmap_mode="r")
    ids = [x for x in open(os.path.join(d, "frame_ids_test.txt")).read().split("\n") if x]
    n = lg.shape[0]
    if lg.dtype != np.float32 or lg.ndim != 3:
        prob.append(f"logits dtype/shape {lg.dtype} {lg.shape}")
    if not (len(ids) == n == lab.shape[0] == sp.shape[0]) or lab.shape != lg.shape:
        prob.append(f"counts: ids {len(ids)}, logits {lg.shape}, labels {lab.shape}, speed {sp.shape}")
    lo, hi, nonfinite = np.inf, -np.inf, 0
    for a in range(0, n, CHUNK):
        c = np.asarray(lg[a:a + CHUNK])
        nonfinite += int((~np.isfinite(c)).sum())
        lo, hi = min(lo, float(c.min())), max(hi, float(c.max()))
    if nonfinite:
        prob.append(f"{nonfinite} non-finite logits")
    if not hi > lo:
        prob.append("constant logits")
    lab_hash = hashlib.sha1()
    for a in range(0, n, CHUNK):
        lab_hash.update(np.ascontiguousarray(lab[a:a + CHUNK]).tobytes())
    mid = n // 2
    probe = hashlib.sha1(np.ascontiguousarray(lg[mid]).tobytes()).hexdigest()
    return dict(frames=n, lo=lo, hi=hi, label_hash=lab_hash.hexdigest(), probe=probe, first_id=ids[0] if ids else "",
                last_id=ids[-1] if ids else "", n_ids=len(ids), problems=prob)


def check_tree(root, held, drives, seeds, jobs=1):
    """Check every file under root and the consistency across networks and seeds; returns (rows, problems)."""
    files = sorted(glob.glob(os.path.join(root, "*", "b*", "*", "seed*", "test_logits.npy")))
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(check_file, files)) if jobs > 1 else [check_file(f) for f in files]
    rows, problems, by_drive, probes = [], [], {}, {}
    for f, r in zip(files, res):
        p = f.split(os.sep)
        h, drive, seed = p[-5], p[-3], p[-2]
        for x in r["problems"]:
            problems.append(f"{h}/{drive}/{seed}: {x}")
        if drive not in r["first_id"]:
            problems.append(f"{h}/{drive}/{seed}: frame ids do not belong to the drive ({r['first_id']})")
        by_drive.setdefault(drive, set()).add((r["frames"], r["label_hash"], r["first_id"], r["last_id"]))
        probes.setdefault((drive, h), []).append(r["probe"])
        probes.setdefault((drive, seed), []).append(r["probe"])
        rows.append(dict(held_out=h, drive=drive, seed=seed, frames=r["frames"], logit_min=r["lo"], logit_max=r["hi"],
                         ok=int(not r["problems"])))
    if len({os.path.relpath(f, root).split(os.sep)[0] for f in files}) != held:
        problems.append("number of held-out networks differs from the expected one")
    if len(by_drive) != drives:
        problems.append(f"{len(by_drive)} drives instead of {drives}")
    for drive, s in by_drive.items():
        if len(s) != 1:
            problems.append(f"{drive}: frames, labels, or ids differ between networks or seeds ({len(s)} variants)")
    for (drive, key), pr in probes.items():
        if len(pr) > 1 and len(set(pr)) == 1:
            problems.append(f"{drive}: identical logits in the middle frame for all files of {key} (copied export?)")
    cnt = {}
    for r in rows:
        cnt.setdefault((r["held_out"], r["drive"]), 0)
        cnt[(r["held_out"], r["drive"])] += 1
    for k, c in cnt.items():
        if c != seeds:
            problems.append(f"{k[0]}/{k[1]}: {c} seeds instead of {seeds}")
    return rows, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root"); ap.add_argument("--held", type=int, default=10); ap.add_argument("--drives", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; give a new file name")
    rows, problems = check_tree(a.root, a.held, a.drives, a.seeds, a.jobs)
    with open(a.out, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} files checked, {len(problems)} problems")
    for p in problems[:50]:
        print("PROBLEM", p)
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
