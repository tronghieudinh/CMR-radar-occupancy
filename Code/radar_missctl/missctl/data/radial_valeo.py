"""Occupancy labels of RADIal on the grid of the FFT-RadNet benchmark, and recording-disjoint splits.

Purpose: the earlier RADIal preparation resized the whole 900-column free-space image (180 degrees) to a
128 x 224 grid, so about half of the cells were occupied by construction. This module rebuilds the labels as the
benchmark loader (valeoai/RADIal, FFTRadNet/dataset/dataset.py) does: keep the central 448 of the 900 columns
(89.6 degrees), then halve both axes with nearest-neighbour sampling, giving 256 range rows x 224 azimuth columns.
A cell is labelled 1 (occupied) when the free-space image is not 255 there, that is, when the cell is not known
to be free; row 0 is the nearest range bin.

Inputs:
    --root   folder holding radar_Freespace/freespace_<sample_id:06d>.png (the extracted RADIal archive)
    --map    configs/radial_frame_sequence_map.csv (columns frame_index, sample_id, sequence)
    --out    new folder to create (must not exist)
Output (in --out):
    labels.npy              uint8 [N, 256, 224], 1 = occupied, frames ordered by frame_index
    frame_ids.txt           '<sequence>_<sample_id:06d>' per frame, so the sequence expression of the pipeline
                            recovers the recording name
    sample_ids.npy          int64 [N]
    split_balanced.json     recordings assigned at random, close to 60/20/20 of the frames (primary)
    split_official.json     validation and test recordings of the benchmark code, all others train (secondary)
    meta.json               map checksum, seed, frame counts per split and per recording list
Both split files have the form {"frames": {"train": [row indices], "val": [...], "test": [...]}}.
Run:  python -m missctl.data.radial_valeo --root R --map M --out O [--seed 2026]
"""
import argparse
import collections
import csv
import hashlib
import json
import os

import numpy as np
from PIL import Image

from missctl.data import radial_split

CROP_LEFT, CROP_WIDTH, ROWS_IN = 226, 448, 512        # (900 - 448) / 2 = 226 columns removed on each side
GRID = (256, 224)                                      # range rows x azimuth columns after halving
FREE = 255                                             # value of free cells in the free-space image


def free_to_occupied(image):
    """uint8 [512, 900] free-space image -> uint8 [256, 224], 1 where the cell is not free.

    Crop and resize are done by Pillow (the library the benchmark loader uses), nearest-neighbour sampling.
    """
    pil = Image.fromarray(np.asarray(image, np.uint8))
    if pil.size != (900, ROWS_IN):
        raise ValueError(f"free-space image must be 512 x 900, got {pil.size[1]} x {pil.size[0]}")
    pil = pil.crop((CROP_LEFT, 0, CROP_LEFT + CROP_WIDTH, ROWS_IN)).resize((GRID[1], GRID[0]), Image.NEAREST)
    return (np.asarray(pil) != FREE).astype(np.uint8)


def read_map_rows(path):
    """[(frame_index, sample_id, sequence)] sorted by frame_index; duplicates are an error."""
    rows, seen = [], set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["frame_index"] in seen:
                raise ValueError(f"frame index {r['frame_index']} listed twice in {path}")
            seen.add(r["frame_index"])
            rows.append((r["frame_index"], int(r["sample_id"]), r["sequence"]))
    return sorted(rows)


def split_indices(sequences, assignment):
    """{split: [row index]} from the per-row recording names and a {recording: split} dictionary."""
    out = {k: [] for k in radial_split.SPLITS}
    for i, s in enumerate(sequences):
        out[assignment[s]].append(i)
    return out


def build(root, map_path, out, seed=2026):
    """Write the folder described in the module docstring; refuses to touch an existing `out`."""
    rows = read_map_rows(map_path)
    folder = os.path.join(root, "radar_Freespace")
    names = [f"freespace_{sid:06d}.png" for _, sid, _ in rows]
    missing = [n for n in names if not os.path.exists(os.path.join(folder, n))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} free-space images missing, first: {missing[0]}")
    sequences = [s for _, _, s in rows]
    counts = collections.Counter(sequences)
    assignments = {"balanced": radial_split.assign_balanced(counts, seed),
                   "official": radial_split.assign_official(set(counts))}
    os.makedirs(out)                                                      # fails if the folder exists
    labels = np.lib.format.open_memmap(os.path.join(out, "labels.npy"), "w+", np.uint8, (len(rows),) + GRID)
    for i, n in enumerate(names):
        with Image.open(os.path.join(folder, n)) as im:
            labels[i] = free_to_occupied(np.asarray(im))
    labels.flush()
    with open(os.path.join(out, "frame_ids.txt"), "x", encoding="utf-8") as f:
        f.writelines(f"{s}_{sid:06d}\n" for (_, sid, s) in rows)
    np.save(os.path.join(out, "sample_ids.npy"), np.array([sid for _, sid, _ in rows], np.int64))
    meta = dict(seed=seed, grid=list(GRID), frames=len(rows), occupied_fraction=float(labels.mean()))
    with open(map_path, "rb") as f:
        meta["map_sha256"] = hashlib.sha256(f.read()).hexdigest()
    for name, assign in assignments.items():
        idx = split_indices(sequences, assign)
        with open(os.path.join(out, f"split_{name}.json"), "x", encoding="utf-8") as f:
            json.dump({"frames": idx}, f)
        meta[name] = dict(frames={k: len(v) for k, v in idx.items()},
                          recordings={k: sorted(s for s in assign if assign[s] == k) for k in radial_split.SPLITS})
    with open(os.path.join(out, "meta.json"), "x", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True), p.add_argument("--map", required=True), p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    meta = build(a.root, a.map, a.out, a.seed)
    print("frames", meta["frames"], "occupied fraction", round(meta["occupied_fraction"], 4))
    for k in ("balanced", "official"):
        print(k, meta[k]["frames"])


if __name__ == "__main__":
    main()
