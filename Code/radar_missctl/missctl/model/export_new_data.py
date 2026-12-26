"""Run already-trained occupancy U-Nets on newly converted drives and export their logits, one folder per drive.

Purpose: evaluate a threshold set on the original validation split on drives that were never used for
training or calibration.

Inputs
  --train_data  converted folder the networks were trained on (gives the input mean/std and the runs)
  --new_data    converted folder with the new drives (frames of split part --part are used)
  --runs        folder with seed<seed>/model.pt and model.pt.best (default: <train_data>/runs)
Output, readable by the other main.py commands with data.root=<out>/<drive>:
  <out>/<drive>/seed<seed>/test_{logits,labels,speed}.npy, frame_ids_test.txt   from the new drive
  <out>/<drive>/seed<seed>/val_*, frame_ids_val.txt                             links to the original validation export
Existing results are never replaced: if <out> exists, a time-stamped sibling folder is written instead.

Run:  python -m missctl.model.export_new_data --train_data data_boreas --new_data data_new --out shift_logits
The network and normalisation code is the one of missctl.model.train (resume of a finished checkpoint).
"""
import argparse
import copy
import glob
import json
import os
import time
from types import SimpleNamespace

import numpy as np

from . import train as T


def drive_of(frame_id):
    """'<drive>-<block>_<timestamp>' -> '<drive>'."""
    return frame_id.rsplit("_", 1)[0].rsplit("-", 1)[0]


def new_folder(path):
    """Create path, or a time-stamped sibling if it already exists; return the folder that was created."""
    try:
        os.makedirs(path)
        return path
    except FileExistsError:
        path = f"{path.rstrip(os.sep)}_{time.strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(path)          # fails instead of reusing a folder
        return path


def with_new_frames(train_data, new_root):
    """Data object holding the frames of new_root but the input normalisation of the training data."""
    d = copy.copy(train_data)
    d.root = new_root
    d.X = np.load(os.path.join(new_root, "inputs.npy"), mmap_mode="r")
    d.Y = np.load(os.path.join(new_root, "labels.npy"), mmap_mode="r")
    d.speed = np.load(os.path.join(new_root, "speed.npy"))
    with open(os.path.join(new_root, "frame_ids.txt")) as f:
        d.ids = [ln.strip() for ln in f if ln.strip()]
    d.split = {k: np.array([], int) for k in ("train", "val", "test")}    # nothing to train on
    if d.X.shape[1:] != train_data.X.shape[1:]:
        raise ValueError(f"input shape {d.X.shape[1:]} differs from the training data {train_data.X.shape[1:]}")
    return d


def load_predictor(data, run_dir, a):
    """Predictor of the best checkpoint of a finished run; refuses missing or unfinished training."""
    import torch

    ckpt = os.path.join(run_dir, "model.pt")
    for p in (ckpt, ckpt + ".best"):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    done = torch.load(ckpt, map_location="cpu")["epoch"] + 1
    if done != a.epochs:
        raise ValueError(f"{ckpt}: {done} epochs trained, expected {a.epochs}")
    # With all epochs done, train_unet only reloads the weights: its training loop is empty and writes nothing.
    return T.train_unet(data, int(os.path.basename(run_dir)[4:]), a, ckpt)


def link_validation(run_dir, out_dir):
    for p in glob.glob(os.path.join(run_dir, "val_*.npy")) + [os.path.join(run_dir, "frame_ids_val.txt")]:
        os.symlink(os.path.abspath(p), os.path.join(out_dir, os.path.basename(p)))


def export_drive(data, idx, predict, out_dir):
    z = np.lib.format.open_memmap(os.path.join(out_dir, "test_logits.npy"), "w+", np.float32,  # overwrite-ok: new folder
                                  (len(idx),) + data.Y.shape[1:])
    for s in range(0, len(idx), 16):
        z[s:s + 16] = predict(idx[s:s + 16])
    z.flush()
    np.save(os.path.join(out_dir, "test_labels.npy"), np.asarray(data.Y[idx], np.uint8))  # overwrite-ok: new folder
    np.save(os.path.join(out_dir, "test_speed.npy"), data.speed[idx].astype(np.float32))  # overwrite-ok: new folder
    with open(os.path.join(out_dir, "frame_ids_test.txt"), "x") as f:
        f.writelines(data.ids[i] + "\n" for i in idx)


def export(a):
    """a: train_data, new_data, runs, out, part, seeds, epochs, base, cpu, threads. Returns the output folder."""
    runs = a.runs or os.path.join(a.train_data, "runs")
    base = T.Data(a.train_data)
    new = with_new_frames(base, a.new_data)
    with open(os.path.join(a.new_data, "split.json")) as f:
        frames = np.array(json.load(f)["frames"][a.part], int)
    if not len(frames):
        raise ValueError(f"{a.new_data}: split part '{a.part}' is empty")
    drives = np.array([drive_of(new.ids[i]) for i in frames])
    # lr, batch, pos_weight and dice only set up objects that are not used without a training epoch
    net = SimpleNamespace(epochs=a.epochs, base=a.base, cpu=a.cpu, threads=a.threads,
                          lr=5e-4, batch=4, pos_weight=1.0, dice=0.6)
    out = new_folder(a.out)
    for seed in a.seeds:
        run_dir = os.path.join(runs, f"seed{seed}")
        predict = load_predictor(new, run_dir, net)
        for drive in sorted(set(drives)):
            out_dir = os.path.join(out, drive, f"seed{seed}")
            os.makedirs(out_dir)
            export_drive(new, frames[drives == drive], predict, out_dir)
            link_validation(run_dir, out_dir)
            print(f"seed {seed} {drive}: {int((drives == drive).sum())} frames", flush=True)
    with open(os.path.join(out, "export.json"), "x") as f:      # written last: marks a complete export
        json.dump(dict(train_data=os.path.abspath(a.train_data), new_data=os.path.abspath(a.new_data),
                       runs=os.path.abspath(runs), part=a.part, seeds=a.seeds, epochs=a.epochs, base=a.base,
                       drives=sorted(set(drives.tolist()))), f, indent=1)
    print(f"written to {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_data", required=True), ap.add_argument("--new_data", required=True)
    ap.add_argument("--runs"), ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=["val", "test"], default="test")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--epochs", type=int, default=20), ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--cpu", action="store_true"), ap.add_argument("--threads", type=int, default=0)
    export(ap.parse_args())


if __name__ == "__main__":
    main()
