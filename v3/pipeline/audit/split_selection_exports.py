"""Cut the logits exported by a network of the three-way split (addendum B42) into the parts the evaluation reads.

Purpose : a network trained on the three-way split exports "val" = the selection recordings and "test" = the calibration recordings
          followed by the test recordings. The evaluation code reads val (calibration), test, and, for the selection of loss
          parameters, sel. This script writes a new folder with val_* = calibration frames, test_* = test frames, and sel_* = the selection
          frames, selected by the recordings of the manifest. Frames keep their order.
Input   : --run (network folder with val_/test_ logits, labels, frame ids), --manifest (selection_manifest.json), --out (new folder).
Output  : --out/{val,test,sel}_{logits,labels}.npy and frame_ids_{val,test,sel}.txt.
Run     : python split_selection_exports.py --run RUN --manifest JSON --out NEW
"""
import argparse
import json
import os

import numpy as np


def rec_key(frame_id):
    return frame_id.split("@")[1].rsplit("_", 1)[0]


def part_rows(ids, recs):
    """Indices of the frames whose recording is in `recs`."""
    recs = set(recs)
    return [i for i, f in enumerate(ids) if rec_key(f) in recs]


def split_run(run, manifest, out):
    ids_v = [l.strip() for l in open(os.path.join(run, "frame_ids_val.txt")) if l.strip()]
    ids_t = [l.strip() for l in open(os.path.join(run, "frame_ids_test.txt")) if l.strip()]
    sel_rows = part_rows(ids_v, manifest["selection"])
    if len(sel_rows) != len(ids_v):
        raise ValueError("the val export holds frames outside the selection recordings")
    cal_rows, test_rows = part_rows(ids_t, manifest["calibration"]), part_rows(ids_t, manifest["test"])
    if len(cal_rows) + len(test_rows) != len(ids_t) or set(cal_rows) & set(test_rows):
        raise ValueError("the test export does not split into the calibration and test recordings")
    os.makedirs(out)
    for name, src, rows, ids in (("sel", "val", sel_rows, ids_v), ("val", "test", cal_rows, ids_t), ("test", "test", test_rows, ids_t)):
        for kind in ("logits", "labels"):
            a = np.load(os.path.join(run, f"{src}_{kind}.npy"), mmap_mode="r")
            np.save(os.path.join(out, f"{name}_{kind}.npy"), np.asarray(a[rows]))
        with open(os.path.join(out, f"frame_ids_{name}.txt"), "x") as f:
            f.write("\n".join(ids[i] for i in rows))
    return dict(sel=len(sel_rows), cal=len(cal_rows), test=len(test_rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True); ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(split_run(a.run, json.load(open(a.manifest)), a.out))


if __name__ == "__main__":
    main()
