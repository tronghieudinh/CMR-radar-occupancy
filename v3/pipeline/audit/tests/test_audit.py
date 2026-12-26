"""Known-answer tests for audit_logits.py and acf_by_recording.py."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import audit_logits as A  # noqa: E402
import acf_by_recording as C  # noqa: E402


def _run(d, n=6, h=4, w=3, bad=None):
    os.makedirs(d, exist_ok=True)
    for s in ("val", "test"):
        lg = np.zeros((n, h, w), np.float32)
        lb = np.zeros((n, h, w), np.uint8)
        ids = [f"RECORD@2020-01-01_00.00.0{s == 'test'}_{i:06d}" for i in range(n)]
        if bad == "nan" and s == "val":
            lg[1, 1, 1] = np.nan
        if bad == "label2" and s == "val":
            lb[0, 0, 0] = 2
        if bad == "dup" and s == "val":
            ids[1] = ids[0]
        if bad == "interleaved" and s == "val":
            ids = [f"RECORD@2020-01-01_00.00.0{i % 2}_{i:06d}" for i in range(n)]
        np.save(f"{d}/{s}_logits.npy", lg)
        np.save(f"{d}/{s}_labels.npy", lb)
        open(f"{d}/frame_ids_{s}.txt", "w").write("\n".join(ids))


def test_good_run_ok(tmp_path):
    _run(str(tmp_path / "r"))
    assert all(r["ok"] for r in A.audit([str(tmp_path)], (4, 3)))


def test_each_defect_detected(tmp_path):
    for bad in ("nan", "label2", "dup", "interleaved"):
        _run(str(tmp_path / bad), bad=bad)
        rows = A.audit([str(tmp_path / bad)], (4, 3))
        assert not all(r["ok"] for r in rows), bad
    _run(str(tmp_path / "g"))
    assert not all(r["ok"] for r in A.audit([str(tmp_path / "g")], (5, 3)))  # wrong grid


def test_val_test_overlap_flagged(tmp_path):
    _run(str(tmp_path / "o"))
    open(f"{tmp_path}/o/frame_ids_test.txt", "w").write(open(f"{tmp_path}/o/frame_ids_val.txt").read())
    assert [r for r in A.audit([str(tmp_path)], (4, 3)) if r["split"] == "val_test_overlap"][0]["ok"] == 0


def test_acf_known_answers():
    ids = [f"boreas-2021-01-01-00-00-000_{1000000 * i}" for i in range(10)]
    segs = C.segments(ids + [f"boreas-2021-01-01-00-00-001_{1000000 * 50 + 1000000 * i}" for i in range(5)])
    assert segs == [(0, 10), (10, 15)]  # time gap splits the segments
    x = np.tile([1.0, -1.0], 50)  # alternating series: lag-1 ACF = -1, lag-2 = +1
    g, w, _ = C.acf(x, [(0, 100)], maxlag=4)
    assert abs(g[1] + 0.99) < 0.02 and abs(g[2] - 0.98) < 0.03 and abs(w[1] + 0.99) < 0.02
    y = np.concatenate([np.full(50, 0.25), np.full(50, 0.75)])  # two segments with different means
    g2, w2, _ = C.acf(y, [(0, 50), (50, 100)], maxlag=3)
    assert g2[1] > 0.9 and np.all(w2 == 0)  # global ACF high, within-segment series constant
    c = np.array([[0, 0, 0], [0, 0.5, 1], [0, 0.5, 1], [0, 0.5, 1]])
    assert C.crc_index(c, 0.5) == 1  # (0 + 1)/(4+1) <= .5 ; col 1 sum 1.5 -> 0.5 ok ; col 2 sum 3 -> 0.8 no


def test_parallel_equals_serial(tmp_path):
    for i in range(3):
        _run(str(tmp_path / f"r{i}"), bad="nan" if i == 1 else None)
    ser = A.audit([str(tmp_path)], (4, 3), jobs=1)
    par = A.audit([str(tmp_path)], (4, 3), jobs=3)
    assert ser == par and sum(r["ok"] == 0 for r in par) >= 1
