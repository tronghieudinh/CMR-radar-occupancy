"""Audit stored logits (format: <run>/{val,test}_{logits,labels}.npy + frame_ids_*.txt).

Purpose : catch format and consistency errors before any experiment: shapes, dtypes, NaN/Inf,
          label values, frame-id count/uniqueness, contiguity of recordings (required for val only; reported as n_recordings/n_segments for test, where block splits cut recordings), optional speed length, val/test overlap.
Input   : --roots folders searched recursively for run folders (those with val_logits.npy or test_logits.npy);
          --grid H W expected grid (e.g. 256 224 for RADIal, 128 224 for Boreas); --out CSV.
Output  : one CSV row per (run folder, split) and exit status 1 if any row is not ok.
Notes   : row order (row 0 = nearest range) cannot be proven from logits alone; the CSV reports the
          mean label fraction of the first and last 10 % of rows as information only.
Run     : python audit_logits.py --roots DIR [DIR ...] --grid 256 224 --out audit.csv
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CHUNK = 128


def find_runs(root):
    for d, _, files in os.walk(root):
        if "val_logits.npy" in files or "test_logits.npy" in files:
            yield d


def contiguous(keys):
    """True if every key forms one block in the sequence (no key reappears after a different one)."""
    seen, prev = set(), None
    for k in keys:
        if k != prev:
            if k in seen:
                return False
            seen.add(k)
            prev = k
    return True


def key_of(fid):
    """Recording/drive key of a frame id: 'RECORD@2020-11-22_12.27.27_000037' or 'boreas-2021-04-08-12-44-000_<us>'."""
    if "@" in fid:
        return fid.split("@")[1].rsplit("_", 1)[0]
    return "-".join(fid.split("_")[0].split("-")[:-2])


def audit_split(run, split, grid):
    row = dict(run=run, split=split, ok=0)
    p = lambda n: f"{run}/{split}_{n}.npy"
    if not (os.path.exists(p("logits")) and os.path.exists(p("labels"))):
        row["note"] = "missing logits or labels"
        return row
    lg, lb = np.load(p("logits"), mmap_mode="r"), np.load(p("labels"), mmap_mode="r")
    ids = [l.strip() for l in open(f"{run}/frame_ids_{split}.txt") if l.strip()] if os.path.exists(f"{run}/frame_ids_{split}.txt") else []
    row.update(n=lg.shape[0], shape=str(lg.shape[1:]), dtype=str(lg.dtype), label_dtype=str(lb.dtype))
    bad_vals = nonfinite = 0
    occ_first = occ_last = 0.0
    h = lg.shape[1] if lg.ndim == 3 else 1
    k = max(1, h // 10)
    for a in range(0, lg.shape[0], CHUNK):
        x, y = np.asarray(lg[a:a + CHUNK]), np.asarray(lb[a:a + CHUNK])
        nonfinite += int((~np.isfinite(x)).sum())
        bad_vals += int((~np.isin(y, (0, 1))).sum())
        occ_first += float(y[:, :k].sum())
        occ_last += float(y[:, -k:].sum())
    cells = lg.shape[0] * k * lg.shape[2] if lg.ndim == 3 else 1
    sp = p("speed")
    checks = dict(
        ndim_ok=lg.ndim == 3, shape_match=lg.shape == lb.shape,
        grid_ok=tuple(lg.shape[1:]) == tuple(grid), dtype_ok=str(lg.dtype) == "float32" and str(lb.dtype) == "uint8",
        finite=nonfinite == 0, labels_binary=bad_vals == 0,
        ids_count=len(ids) == lg.shape[0], ids_unique=len(set(ids)) == len(ids),
        ids_contiguous=(contiguous([key_of(i) for i in ids]) if ids else False) or split != "val",
        speed_ok=(not os.path.exists(sp)) or np.load(sp, mmap_mode="r").shape[0] == lg.shape[0])
    row.update({k_: int(v) for k_, v in checks.items()})
    keys = [key_of(i) for i in ids]
    row.update(n_recordings=len(set(keys)), n_segments=sum(1 for j, k_ in enumerate(keys) if j == 0 or k_ != keys[j - 1]))
    row.update(nonfinite=nonfinite, label_first10pct=round(occ_first / cells, 4), label_last10pct=round(occ_last / cells, 4))
    row["ok"] = int(all(checks.values()))
    return row


def audit_run(args):
    """All rows of one run folder (the unit of parallel work)."""
    run, grid = args
    rows = [audit_split(run, s, grid) for s in ("val", "test") if os.path.exists(f"{run}/{s}_logits.npy")]
    if all(os.path.exists(f"{run}/frame_ids_{s}.txt") for s in ("val", "test")):
        a = {l.strip() for l in open(f"{run}/frame_ids_val.txt")}
        b = {l.strip() for l in open(f"{run}/frame_ids_test.txt")}
        rows.append(dict(run=run, split="val_test_overlap", ok=int(not (a & b)), n=len(a & b)))
    return rows


def audit(roots, grid, jobs=1):
    runs = [run for r in roots for run in sorted(find_runs(r))]
    if jobs > 1 and len(runs) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            parts = list(ex.map(audit_run, [(r, grid) for r in runs]))
    else:
        parts = [audit_run((r, grid)) for r in runs]
    return [row for part in parts for row in part]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--grid", nargs=2, type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes, one run folder each")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"output exists: {a.out}")
    rows = audit(a.roots, a.grid, a.jobs)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("run", "split", "ok"), k))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r["ok"]]
    print(f"{len(rows) - len(bad)}/{len(rows)} rows ok")
    for r in bad[:20]:
        print("NOT OK:", r["run"], r["split"], {k: v for k, v in r.items() if v == 0 and k not in ("ok",)})
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
