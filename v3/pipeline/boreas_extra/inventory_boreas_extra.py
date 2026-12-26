"""Per-drive inventory of the converted extra Boreas drives.

Purpose : numbers used to assign roles to the extra drives before any result is seen:
          frames, local clock and solar elevation, radar range bin, occupied fraction,
          near-range (<= 15 m) occupied ratio and the share of frames with an empty near range.
Input   : one or more converted folders (prepare-boreas output) with frame_ids.txt, labels.npy,
          observed.npy, meta.json.
Output  : CSV with one row per drive.
Run     : python inventory_boreas_extra.py --data D1 D2 ... --out inventory.csv
"""
import argparse
import csv
import json
import os
import sys
from collections import OrderedDict

import numpy as np

from boreas_extra_lib import frame_time_utc, solar_elevation_deg

R_MAX, NEAR_M = 50.0, 15.0


def drive_of(fid):
    return "-".join(fid.split("_")[0].split("-")[:-1])


def inventory(folder):
    ids = [l.strip() for l in open(f"{folder}/frame_ids.txt") if l.strip()]
    meta = json.load(open(f"{folder}/meta.json"))
    lab = np.load(f"{folder}/labels.npy", mmap_mode="r")
    obs = np.load(f"{folder}/observed.npy", mmap_mode="r")
    H = lab.shape[1]
    near = (np.arange(H) + 0.5) * R_MAX / H <= NEAR_M
    by = OrderedDict()
    for i, f in enumerate(ids):
        by.setdefault(drive_of(f), []).append(i)
    res = meta.get("range_res_by_sequence", {})
    if isinstance(res, str):
        res = eval(res, {"__builtins__": {}})  # noqa: S307 - literal dict written by prepare-boreas
    rows = []
    for d, idx in by.items():
        t = [frame_time_utc(ids[i]) for i in idx]
        mid = t[len(t) // 2]
        occ = np.array([float(lab[i][obs[i]].mean()) if obs[i].any() else np.nan for i in idx])
        nr = np.array([float(lab[i][near][obs[i][near]].mean()) if obs[i][near].any() else np.nan for i in idx])
        rows.append(dict(drive=d, frames=len(idx), utc_start=t[0].isoformat(timespec="minutes"),
                         duration_min=round((t[-1] - t[0]).total_seconds() / 60, 1),
                         solar_elev_mid_deg=round(solar_elevation_deg(mid), 1),
                         range_res_m=res.get(d, ""), occ_frac=round(float(np.nanmean(occ)), 4),
                         near_occ_mean=round(float(np.nanmean(nr)), 4),
                         near_empty_frames=round(float(np.mean(nr == 0)), 4)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"output exists: {a.out}")
    rows = [r for d in a.data for r in inventory(d)]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} drives written to {a.out}")


if __name__ == "__main__":
    main()
