"""Lay out the stored range-azimuth inputs as a training folder that missctl.model.train (main.py train) reads.

Purpose: the U-Net trainer reads <folder>/{inputs.npy, labels.npy, speed.npy, frame_ids.txt, split.json}. The range-azimuth inputs
(ra_input.npy of missctl.data.radial_range_azimuth_build) and the RADIal occupancy labels already exist; this adds the missing pieces
without copying the large arrays (inputs.npy and labels.npy are symbolic links). RADIal has no ego speed, so speed.npy is all zeros
(the trainer only exports it next to the logits).
Inputs: --ra (folder with ra_input.npy), --data (missctl.data.radial_valeo folder: labels.npy, frame_ids.txt, split_<name>.json),
        --split (default balanced). Output: the files above inside --ra; existing files are never replaced (an existing file is an error).
Run:  python -m missctl.data.radial_range_azimuth_link --ra RA_DIR --data VALEO_DATA_DIR [--split balanced]
"""
import argparse
import json
import os
import shutil

import numpy as np


def link(ra_dir, data, split="balanced"):
    """Create inputs.npy, labels.npy, speed.npy, frame_ids.txt, split.json in `ra_dir`; returns the number of frames."""
    ra_dir, data = os.path.abspath(ra_dir), os.path.abspath(data)
    inputs = np.load(os.path.join(ra_dir, "ra_input.npy"), mmap_mode="r")
    labels = np.load(os.path.join(data, "labels.npy"), mmap_mode="r")
    if len(inputs) != len(labels) or inputs.shape[2:] != labels.shape[1:]:
        raise ValueError(f"inputs {inputs.shape} and labels {labels.shape} do not match")
    os.symlink(os.path.join(ra_dir, "ra_input.npy"), os.path.join(ra_dir, "inputs.npy"))
    os.symlink(os.path.join(data, "labels.npy"), os.path.join(ra_dir, "labels.npy"))
    with open(os.path.join(ra_dir, "speed.npy"), "xb") as f:
        np.save(f, np.zeros(len(inputs), np.float32))
    with open(os.path.join(data, "frame_ids.txt"), encoding="utf-8") as src, open(os.path.join(ra_dir, "frame_ids.txt"), "x", encoding="utf-8") as dst:
        shutil.copyfileobj(src, dst)
    with open(os.path.join(data, f"split_{split}.json"), encoding="utf-8") as f:
        frames = json.load(f)["frames"]
    with open(os.path.join(ra_dir, "split.json"), "x", encoding="utf-8") as f:
        json.dump({"frames": frames}, f)
    return int(len(inputs))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ra", required=True), p.add_argument("--data", required=True), p.add_argument("--split", default="balanced")
    a = p.parse_args()
    print("frames", link(a.ra, a.data, a.split))


if __name__ == "__main__":
    main()
