"""Known-answer tests for the three-way selection split (addendum B42)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import make_selection_split as M


def toy(n_train=10, n_val=3, n_test=2, per=4):
    ids, frames, k = [], dict(train=[], val=[], test=[]), 0
    for role, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for r in range(n):
            for f in range(per):
                ids.append(f"RECORD@2020-11-22_{role}{r:02d}_{f:06d}")
                frames[role].append(len(ids) - 1)
            k += 1
    return ids, frames


def test_rec_key_drops_the_frame_counter():
    assert M.rec_key("RECORD@2020-11-22_12.33.52_001233") == "2020-11-22_12.33.52"


def test_split_roles_are_disjoint_and_counts_add_up():
    ids, fr = toy()
    new, man = M.make_split(ids, fr, 3, 2026)
    assert len(man["selection"]) == 3 and len(man["training"]) == 7
    assert len(new["val"]) == 12 and len(new["train"]) == 28 and len(new["test"]) == 20
    assert not set(new["train"]) & set(new["val"]) and not set(new["train"]) & set(new["test"]) and not set(new["val"]) & set(new["test"])
    assert sorted(new["train"] + new["val"]) == sorted(fr["train"])
    assert sorted(new["test"]) == sorted(fr["val"] + fr["test"])
    assert man["calibration_frames"] == 12 and man["test_frames"] == 8


def test_whole_recordings_and_determinism():
    ids, fr = toy()
    a, _ = M.make_split(ids, fr, 3, 7)
    b, _ = M.make_split(ids, fr, 3, 7)
    c, _ = M.make_split(ids, fr, 3, 8)
    assert a == b and a != c
    assert not set(M.rec_key(ids[i]) for i in a["val"]) & set(M.rec_key(ids[i]) for i in a["train"])


def test_invalid_selection_size_is_rejected():
    ids, fr = toy()
    with pytest.raises(ValueError):
        M.make_split(ids, fr, 10, 1)


def test_write_creates_a_new_folder_only(tmp_path):
    ids, fr = toy()
    d = tmp_path / "data"; d.mkdir()
    (d / "frame_ids.txt").write_text("\n".join(ids)); (d / "meta.json").write_text("{}")  # overwrite-ok: test data in a temporary folder
    np.save(d / "labels.npy", np.zeros(1)); np.save(d / "sample_ids.npy", np.zeros(1))
    json.dump({"frames": fr}, open(d / "split_balanced.json", "w"))  # overwrite-ok: test data in a temporary folder
    m = M.write(str(d), str(tmp_path / "out"), 3, 2026)
    assert os.path.islink(tmp_path / "out" / "labels.npy") and m["n_sel"] == 3
    with pytest.raises(FileExistsError):
        M.write(str(d), str(tmp_path / "out"), 3, 2026)
