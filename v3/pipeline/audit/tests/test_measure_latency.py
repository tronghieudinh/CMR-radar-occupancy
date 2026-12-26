"""Known-answer tests for measure_latency.py (addendum B21)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import measure_latency as M  # noqa: E402


def test_time_call_measures_a_known_sleep_and_drops_the_warmup():
    t = M.time_call(lambda i: time.sleep(0.02 if i < 2 else 0.005), n=5, warmup=2)
    assert len(t) == 5                                   # the two slow warm-up calls are not in the result
    assert np.all(t >= 5.0) and np.median(t) < 15.0


def test_summarize_gives_known_percentiles():
    out = M.summarize({"x": np.arange(1.0, 101.0)})
    n, med, p95, p99 = out["x"]
    assert n == 100 and med == 50.5 and abs(p95 - 95.05) < 1e-9 and abs(p99 - 99.01) < 1e-9


def test_vehicle_scores_takes_window_maxima_of_the_first_occupied_cells():
    s = np.zeros((10, 10)); s[3, 3] = 7.0; s[5, 8] = 2.0
    occ = np.zeros((10, 10), bool); occ[2, 2] = True; occ[5, 7] = True
    assert list(M.vehicle_scores(s, occ)) == [7.0, 2.0]


def test_components_run_on_a_small_synthetic_sequence_and_return_positive_times():
    rng = np.random.default_rng(0)
    rows, cols = M.T.ROWS, M.T.COLS
    logits = rng.normal(-3, 2, (6, rows, cols)); labels = np.zeros((6, rows, cols)); labels[:, 40:60, 100:120] = 1
    rules = M.build_rules(rng.normal(-3, 2, (40, rows, cols)))
    t = M.measure_components(logits, labels, rules, frames=3, warmup=1)
    assert set(t) == set(M.COMPONENTS)
    assert all(len(v) == 3 and np.all(v > 0) for v in t.values())


def test_write_outputs_does_not_overwrite_and_summarises(tmp_path):
    times = {"a": np.array([1.0, 2.0, 3.0])}
    p1 = M.write_outputs(str(tmp_path / "r"), times)
    p2 = M.write_outputs(str(tmp_path / "r"), times)    # same prefix again: a time-stamped prefix must be used
    assert p1 != p2 and os.path.exists(p1 + "_summary.csv") and os.path.exists(p2 + "_summary.csv")
    assert "a,3,2.0000" in open(p1 + "_summary.csv").read()


def test_unet_has_the_parameter_count_of_the_paper_and_the_output_shape():
    import pytest
    torch = pytest.importorskip("torch")
    net = M.build_unet()
    assert sum(p.numel() for p in net.parameters()) == 1085737
    assert tuple(net(torch.zeros(1, 3, 256, 224)).shape) == (1, 256, 224)


def test_with_totals_sums_per_frame_and_keeps_the_components():
    x = {k: np.array([1.0, 2.0]) for k in M.COMPONENTS}
    x["astar"] = np.array([10.0, 20.0])
    out = M.with_totals(x)
    assert list(out["added_core"]) == [4.0, 8.0]                    # four components of 1 and 2 ms
    assert list(out["added_all"]) == [4.0 + 1.0 + 10.0, 8.0 + 2.0 + 20.0]
    assert "mask" in out and "added_core" not in x                  # the input is not modified
