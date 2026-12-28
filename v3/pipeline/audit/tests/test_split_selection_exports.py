"""Known-answer test for cutting the exports of a three-way split network (addendum B42)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import split_selection_exports as X


def fid(rec, k):
    return f"RECORD@2020-11-22_{rec}_{k:06d}"


def make_run(tmp, val_recs, test_recs, per=3):
    os.makedirs(tmp)
    for part, recs in (("val", val_recs), ("test", test_recs)):
        ids = [fid(r, k) for r in recs for k in range(per)]
        np.save(os.path.join(tmp, f"{part}_logits.npy"), np.arange(len(ids) * 4, dtype=np.float32).reshape(len(ids), 2, 2))
        np.save(os.path.join(tmp, f"{part}_labels.npy"), np.ones((len(ids), 2, 2), np.uint8))
        open(os.path.join(tmp, f"frame_ids_{part}.txt"), "w").write("\n".join(ids))  # overwrite-ok: test data in a temporary folder


def test_parts_follow_the_recordings_and_keep_order(tmp_path):
    run = str(tmp_path / "run")
    make_run(run, ["s1", "s2"], ["c1", "t1", "c2", "t2"])
    D = "2020-11-22_"
    man = dict(selection=[D + "s1", D + "s2"], calibration=[D + "c1", D + "c2"], test=[D + "t1", D + "t2"])
    n = X.split_run(run, man, str(tmp_path / "out"))
    assert n == dict(sel=6, cal=6, test=6)
    cal = np.load(tmp_path / "out" / "val_logits.npy")
    full = np.load(tmp_path / "run" / "test_logits.npy")
    assert np.array_equal(cal, full[[0, 1, 2, 6, 7, 8]])
    ids = open(tmp_path / "out" / "frame_ids_test.txt").read().split("\n")
    assert ids[0].startswith("RECORD@2020-11-22_t1") and len(ids) == 6


def test_frames_outside_the_manifest_stop_the_run(tmp_path):
    run = str(tmp_path / "run")
    make_run(run, ["s1", "zz"], ["c1", "t1"])
    with pytest.raises(ValueError):
        X.split_run(run, dict(selection=["2020-11-22_s1"], calibration=["2020-11-22_c1"], test=["2020-11-22_t1"]), str(tmp_path / "out"))
