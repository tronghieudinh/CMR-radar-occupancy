"""Known-answer tests for compare_logit_exports."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import compare_logit_exports as X  # noqa: E402


def test_compare_arrays_known_values():
    a = np.array([[-1.0, 0.5, 2.0]]); b = np.array([[-1.0, -0.5, 2.25]])
    r = X.compare_arrays(a, b, (0.0, 1.0))
    assert r["cells"] == 3 and r["max_abs_diff"] == 1.0
    assert abs(r["mean_abs_diff"] - 1.25 / 3) < 1e-12
    assert r["flips_at_0"] == 1 and r["flips_at_1"] == 0    # 0.5 -> -0.5 crosses 0; 2.0 -> 2.25 stays above 1
    with pytest.raises(ValueError):
        X.compare_arrays(np.zeros((2, 2)), np.zeros((3, 2)))


def test_compare_dirs_identical_and_perturbed(tmp_path):
    rg = np.random.default_rng(0)
    x = rg.normal(size=(6, 4, 5)).astype(np.float32)
    for d, arr in (("a", x), ("b", x + np.float32(1e-3))):
        p = tmp_path / d / "seqA" / "seed1"; p.mkdir(parents=True)
        np.save(p / "val_logits.npy", arr)
    rows = X.compare_dirs(str(tmp_path / "a"), str(tmp_path / "b"))
    assert len(rows) == 1 and rows[0]["frames"] == 6 and abs(rows[0]["max_abs_diff"] - 1e-3) < 1e-6
    same = X.compare_dirs(str(tmp_path / "a"), str(tmp_path / "a"), frames_per_file=3)
    assert same[0]["frames"] == 3 and same[0]["max_abs_diff"] == 0.0 and same[0]["flips_at_0"] == 0
