"""Split the prepared RADIal frames by recording sequence, so that no recording contributes to two splits.

Purpose: the earlier preparation named frames by a running index and split them at random per frame, which
put neighbouring frames of one recording into training, validation and test. This module builds a new view of
the same prepared files in which every frame id carries its recording name and the splits are disjoint in
recordings.

Inputs:
    --prepared  folder with radar/<index>.npz and labels/<index>.npz (index = six digits)
    --map       CSV with columns frame_index, sequence (one row per prepared frame)
    --out       new folder to create (must not exist)
    --split     'official' (validation and test recordings published with the RADIal benchmark code, all
                other recordings train) or 'balanced' (recordings assigned at random, close to 60/20/20
                of the frames)
Output: <out>/radar, <out>/labels (relative symbolic links named <sequence>_<index>.npz), <out>/splits/
    {train,val,test}.txt and <out>/split_manifest.json. Frame ids end in '_<index>', so the pipeline's
    default sequence expression recovers the recording name.
Run:  python -m missctl.data.radial_split --prepared P --map M --out O [--split official]
"""
import argparse
import collections
import csv
import hashlib
import json
import os

import numpy as np

# Validation and test recordings of the 'sequence' mode in valeoai/RADIal, FFTRadNet/dataset/dataloader.py.
OFFICIAL = {
    "val": ["RECORD@2020-11-22_12.49.56", "RECORD@2020-11-22_12.11.49",
            "RECORD@2020-11-22_12.28.47", "RECORD@2020-11-21_14.25.06"],
    "test": ["RECORD@2020-11-22_12.45.05", "RECORD@2020-11-22_12.25.47",
             "RECORD@2020-11-22_12.03.47", "RECORD@2020-11-22_12.54.38"],
}
SPLITS = ("train", "val", "test")


def read_map(path):
    """Return {frame_index (str): sequence} from the map CSV; duplicate indices are an error."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row["frame_index"]
            if key in out:
                raise ValueError(f"frame index {key} listed twice in {path}")
            out[key] = row["sequence"]
    return out


def assign_official(sequences):
    """{sequence: split} using the published validation and test recordings; every listed one must exist."""
    missing = [s for v in OFFICIAL.values() for s in v if s not in sequences]
    if missing:
        raise ValueError(f"published recordings not found in the map: {missing}")
    lookup = {s: k for k, v in OFFICIAL.items() for s in v}
    return {s: lookup.get(s, "train") for s in sequences}


def assign_balanced(counts, seed, fractions=(0.6, 0.2, 0.2)):
    """{sequence: split}: visit recordings in random order, longest remaining deficit (in frames) first.

    counts: {sequence: number of frames}. Deterministic for a given seed.
    """
    names = sorted(counts)
    order = np.random.default_rng(seed).permutation(len(names))
    total = sum(counts.values())
    have = dict.fromkeys(SPLITS, 0)
    out = {}
    for i in order:
        s = names[i]
        k = max(SPLITS, key=lambda name: fractions[SPLITS.index(name)] * total - have[name])
        out[s] = k
        have[k] += counts[s]
    return out


def build(prepared, map_path, out, split="official", seed=2026):
    """Create the by-recording view; returns {split: list of new frame ids}. Never writes into `out` if it exists."""
    frames = read_map(map_path)
    for sub in ("radar", "labels"):
        found = {n[:-4] for n in os.listdir(os.path.join(prepared, sub)) if n.endswith(".npz")}
        if found != set(frames):
            raise ValueError(f"{sub}: {len(found - set(frames))} files without a map row, "
                             f"{len(set(frames) - found)} map rows without a file")
    counts = collections.Counter(frames.values())
    assign = assign_official(set(counts)) if split == "official" else assign_balanced(counts, seed)
    ids = {k: [] for k in SPLITS}
    os.makedirs(out)                                                      # fails if the folder exists
    for sub in ("radar", "labels", "splits"):
        os.mkdir(os.path.join(out, sub))
    for index in sorted(frames):
        new = f"{frames[index]}_{index}"
        ids[assign[frames[index]]].append(new)
        for sub in ("radar", "labels"):
            target = os.path.relpath(os.path.join(prepared, sub, index + ".npz"), os.path.join(out, sub))
            os.symlink(target, os.path.join(out, sub, new + ".npz"))
    for k in SPLITS:
        with open(os.path.join(out, "splits", k + ".txt"), "x", encoding="utf-8") as f:
            f.write("".join(i + "\n" for i in ids[k]))
    with open(map_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    manifest = dict(split=split, seed=seed if split == "balanced" else None, map_sha256=digest,
                    frames={k: len(ids[k]) for k in SPLITS},
                    sequences={k: sorted(s for s in assign if assign[s] == k) for k in SPLITS})
    with open(os.path.join(out, "split_manifest.json"), "x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prepared", required=True), p.add_argument("--map", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=["official", "balanced"], default="official")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    ids = build(a.prepared, a.map, a.out, a.split, a.seed)
    print("frames", {k: len(v) for k, v in ids.items()}, "->", a.out)


if __name__ == "__main__":
    main()
