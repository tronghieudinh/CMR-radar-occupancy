"""Make leave-one-drive-out versions of a converted Boreas folder.

Purpose: reference values of the shift ratio on drives that a network has never seen under ordinary conditions.

Input   a converted folder (inputs/labels/observed/speed.npy, frame_ids.txt, meta.json, split.json)
Output  <out>/<drive>/ for every drive: links to the arrays of the input folder and a new split.json with
          train, val = the train and val frames of the input split, without the held-out drive
          test       = every frame of the held-out drive
Existing results are never replaced: if <out> exists, a time-stamped sibling folder is written instead.

Run:  python -m missctl.data.leave_drive_out --data data_boreas --out data_boreas_lodo
Then: python main.py train --data data_boreas_lodo/<drive> --seeds 2026
"""
import argparse
import json
import os

from ..model.export_new_data import drive_of, new_folder

LINKED = ("inputs.npy", "labels.npy", "observed.npy", "speed.npy", "frame_ids.txt")


def leave_out(split, drives, held_out):
    """split: dict part -> frame indices; drives: drive name of every frame. Returns the new frames dict."""
    keep = {p: [i for i in split[p] if drives[i] != held_out] for p in ("train", "val")}
    keep["test"] = [i for i, d in enumerate(drives) if d == held_out]
    return keep


def make(data, out):
    with open(os.path.join(data, "frame_ids.txt")) as f:
        drives = [drive_of(ln.strip()) for ln in f if ln.strip()]
    with open(os.path.join(data, "split.json")) as f:
        split = json.load(f)["frames"]
    with open(os.path.join(data, "meta.json")) as f:
        meta = json.load(f)
    out = new_folder(out)
    for held in sorted(set(drives)):
        d = os.path.join(out, held)
        os.makedirs(d)
        for name in LINKED:
            if os.path.exists(os.path.join(data, name)):
                os.symlink(os.path.abspath(os.path.join(data, name)), os.path.join(d, name))
        frames = leave_out(split, drives, held)
        with open(os.path.join(d, "split.json"), "x") as f:
            json.dump({"held_out": held, "frames": frames}, f)
        with open(os.path.join(d, "meta.json"), "x") as f:
            json.dump(dict(meta, split_mode="leave_one_drive_out", held_out=held), f, indent=1)
        print(f"{held}: train/val/test {len(frames['train'])}/{len(frames['val'])}/{len(frames['test'])}")
    print(f"written to {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True), ap.add_argument("--out", required=True)
    a = ap.parse_args()
    make(a.data, a.out)
