"""Three-way recording split of RADIal with a selection set taken from the training recordings (addendum B42).

Purpose : the registered split trains on 57 recordings, selects the checkpoint and the loss parameters on the 18 validation recordings
          that also calibrate the threshold, and tests on 16 recordings. Here n_sel training recordings (default 6) are set aside as a
          selection set that no calibration uses; the networks train on the remaining training recordings. Validation and test
          recordings are untouched. The folder written has the layout that train_fftradnet and the U-Net trainer read, with
          val = selection recordings (used for the checkpoint) and test = the 18 calibration plus the 16 test recordings (exported
          together; split_exports.py cuts them apart afterwards).
Input   : --data (folder with frame_ids.txt, split_balanced.json, labels.npy, sample_ids.npy, meta.json), --out (new folder), --n_sel, --seed.
Output  : --out/split_balanced.json, selection_manifest.json (recordings of every role, counts, seed), links or copies of the data files.
Run     : python make_selection_split.py --data DATA --out NEW [--n_sel 6] [--seed 2026]
"""
import argparse
import json
import os
import shutil

import numpy as np


def rec_key(frame_id):
    """Recording of a frame id such as RECORD@2020-11-22_12.33.52_001233."""
    return frame_id.split("@")[1].rsplit("_", 1)[0]


def recordings(frame_ids, rows):
    """{recording: sorted frame indices} of the given frame rows."""
    out = {}
    for r in rows:
        out.setdefault(rec_key(frame_ids[r]), []).append(int(r))
    return {k: sorted(v) for k, v in out.items()}


def make_split(frame_ids, frames, n_sel=6, seed=2026):
    """New split {train, val, test} of frame indices and the manifest; val = n_sel recordings drawn from the training recordings."""
    train = recordings(frame_ids, frames["train"])
    names = sorted(train)
    if not 0 < n_sel < len(names):
        raise ValueError("n_sel must be between 1 and the number of training recordings minus one")
    perm = np.random.default_rng(seed).permutation(len(names))
    sel = sorted(names[i] for i in perm[:n_sel])
    rest = [k for k in names if k not in sel]
    rows = lambda ks: sorted(r for k in ks for r in train[k])
    cal, test = recordings(frame_ids, frames["val"]), recordings(frame_ids, frames["test"])
    new = dict(train=rows(rest), val=rows(sel), test=sorted(list(frames["val"]) + list(frames["test"])))
    manifest = dict(seed=seed, n_sel=n_sel, selection=sel, training=rest, calibration=sorted(cal), test=sorted(test),
                    frames={k: len(v) for k, v in new.items()}, calibration_frames=sum(len(v) for v in cal.values()),
                    test_frames=sum(len(v) for v in test.values()))
    return new, manifest


def write(data, out, n_sel, seed):
    ids = [l.strip() for l in open(os.path.join(data, "frame_ids.txt"), encoding="utf-8") if l.strip()]
    frames = json.load(open(os.path.join(data, "split_balanced.json")))["frames"]
    new, manifest = make_split(ids, frames, n_sel, seed)
    os.makedirs(out)
    for name in ("labels.npy", "sample_ids.npy"):
        os.symlink(os.path.abspath(os.path.join(data, name)), os.path.join(out, name))
    for name in ("frame_ids.txt", "meta.json"):
        shutil.copyfile(os.path.join(data, name), os.path.join(out, name))  # overwrite-ok: copies into a folder that this call just created
    with open(os.path.join(out, "split_balanced.json"), "x") as f:
        json.dump({"frames": new}, f)
    with open(os.path.join(out, "selection_manifest.json"), "x") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_sel", type=int, default=6); ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    m = write(a.data, a.out, a.n_sel, a.seed)
    print(json.dumps({k: m[k] for k in ("seed", "n_sel", "selection", "frames")}, indent=1))


if __name__ == "__main__":
    main()
