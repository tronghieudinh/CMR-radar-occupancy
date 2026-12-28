"""Export the occupied cells and the front-edge cells of a few frames for the edge-cell figure (addendum B35d).

Purpose : show, on many frames and on two datasets, which cells the front-edge term of the safe loss treats as the edge (the first K_e occupied cells
          along each azimuth column inside the region of interest, counted from the sensor outward, kept if their 8-connected cluster has at
          least c_min cells). Only labels are read; no score, threshold or network enters.
Rule    : fixed before any frame was viewed. RADIal: among the test frames of the recordings that contain a vehicle (radar point within 50 m), sort by
          (number of edge cells, frame id) and take positions floor(q (m - 1)) for q = 0.1, 0.3, 0.5, 0.7, 0.9. Boreas: the test frames of the first
          held-out drive in name order, seed 2026, positions for q = 0.1, 0.5, 0.9 by the same sort.
Input   : --radial_run (test_labels.npy, frame_ids_test.txt), --labels_csv (RADIal vehicle points), --boreas_run (test_labels.npy, frame_ids_test.txt).
Output  : <prefix>.csv with one row per run of occupied cells ("occ"), of edge cells ("edge"), or of kept edge cells ("kept") in a column: dataset, frame,
          kind, col, row_start, row_end (inclusive; row 0 is the nearest range), and <prefix>.json with the frames and their counts.
Run     : python export_edge_cells.py --radial_run RUN --labels_csv L --boreas_run RUN --out prefix
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sa_cmr"))
import tn1_tn2_radial_val as T  # noqa: E402

K_EDGE, C_MIN, R_MAX = 2, 2, 50.0
RADIAL_QUANTILES, BOREAS_QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9), (0.1, 0.5, 0.9)


def edge_masks(label, range_m, k_edge=K_EDGE, c_min=C_MIN, r_max=R_MAX):
    """(occupied, edge, kept) boolean maps; edge = first k_edge occupied cells of each column within r_max; kept = edge cells of 8-connected clusters of >= c_min."""
    occ = np.asarray(label) > 0
    roi = occ & (range_m <= r_max)[:, None]
    edge = roi & (np.cumsum(roi, axis=0) <= k_edge)
    lab, n = ndimage.label(edge, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    kept = edge & (sizes[lab] >= c_min) & (lab > 0)
    return occ, edge, kept


def runs(mask_col):
    """Inclusive (start, end) row runs of True values in a boolean column."""
    idx = np.flatnonzero(mask_col)
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[cuts + 1]))
    ends = np.concatenate((idx[cuts], [idx[-1]]))
    return list(zip(starts.tolist(), ends.tolist()))


def pick(counts_ids, quantiles):
    """Positions floor(q (m - 1)) of the (count, id)-sorted candidates, as (count, id) pairs."""
    cand = sorted(counts_ids)
    m = len(cand)
    return [cand[int(np.floor(q * (m - 1)))] for q in quantiles]


def frame_counts(labels, ids, range_m, frames):
    out = []
    for i in frames:
        _, edge, _ = edge_masks(labels[i], range_m)
        out.append((int(edge.sum()), ids[i], i))
    return out


def export_frame(dataset, fid, label, range_m):
    occ, edge, kept = edge_masks(label, range_m)
    lab, n = ndimage.label(edge, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    rows = [dict(dataset=dataset, frame=fid, kind=k, col=c, row_start=a, row_end=b)
            for k, m in (("occ", occ), ("edge", edge), ("kept", kept)) for c in range(m.shape[1]) for a, b in runs(m[:, c])]
    info = dict(dataset=dataset, frame=fid, edge_cells=int(edge.sum()), clusters=int(n), clusters_ge_cmin=int((sizes >= C_MIN).sum()), kept_cells=int(kept.sum()))
    return rows, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--radial_run", required=True); ap.add_argument("--labels_csv", required=True); ap.add_argument("--boreas_run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ts = time.strftime("%Y%m%d_%H%M%S")
    prefix = a.out if not os.path.exists(a.out + ".csv") else f"{a.out}_{ts}"
    rows, infos = [], []
    lab = np.load(f"{a.radial_run}/test_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{a.radial_run}/frame_ids_test.txt") if l.strip()]
    veh = T.read_vehicles(a.labels_csv)
    with_veh = {T.rec_key(f) for f in ids if f in veh}
    frames = [i for i, f in enumerate(ids) if T.rec_key(f) in with_veh]
    for _, fid, i in pick(frame_counts(lab, ids, T.RANGE_M, frames), RADIAL_QUANTILES):
        r, info = export_frame("RADIal", fid, lab[ids.index(fid)], T.RANGE_M)
        rows += r; infos.append(info)
    labb = np.load(f"{a.boreas_run}/test_labels.npy", mmap_mode="r")
    idsb = [l.strip() for l in open(f"{a.boreas_run}/frame_ids_test.txt") if l.strip()]
    range_b = (np.arange(labb.shape[1]) + 0.5) * (R_MAX / labb.shape[1])
    for _, fid, i in pick(frame_counts(labb, idsb, range_b, range(len(idsb))), BOREAS_QUANTILES):
        r, info = export_frame("Boreas", fid, labb[idsb.index(fid)], range_b)
        rows += r; infos.append(info)
    with open(prefix + ".csv", "x", newline="") as f:      # overwrite-ok: mode "x" refuses an existing file
        w = csv.DictWriter(f, fieldnames=["dataset", "frame", "kind", "col", "row_start", "row_end"]); w.writeheader(); w.writerows(rows)
    with open(prefix + ".json", "x") as f:                  # overwrite-ok: mode "x" refuses an existing file
        json.dump(infos, f, indent=1)
    print(f"{len(infos)} frames, {len(rows)} runs written to {prefix}.csv")


if __name__ == "__main__":
    main()
