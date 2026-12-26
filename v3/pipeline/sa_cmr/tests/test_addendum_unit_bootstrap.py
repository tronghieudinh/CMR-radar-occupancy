"""Known-answer tests of the per-recording losses and their bootstrap summary (addendum B12)."""
import numpy as np
import pytest

import addendum_unit_bootstrap as U
import baselines_g1_g2 as B

G = len(B.GRID)


def step_curve(n_frames, first_one):
    """Loss 0 for thresholds below `first_one` and 1 from there on (nondecreasing, like a loss curve)."""
    c = np.zeros((n_frames, G)); c[:, first_one:] = 1.0
    return c


def test_unit_losses_threshold_and_test_loss_known_answer():
    curves = np.concatenate([step_curve(6, 5), step_curve(2, 3)])       # frames 0-5 calibration, 6-7 test (test losses switch earlier)
    k, ok, per = U.unit_losses(curves, [(0, 2), (2, 4), (4, 6)], [(6, 7), (7, 8)], 0.5)
    # three units of loss 0 up to index 4: (3 * 0 + 1) / 4 <= 0.5 holds up to index 4 and fails at 5 (loss 1: 4 / 4)
    assert ok and k == 4
    assert np.array_equal(per, [1.0, 1.0])                              # the test frames already have loss 1 at index 4 (first_one = 3)
    k2, ok2, _ = U.unit_losses(curves, [(0, 2), (2, 4), (4, 6)], [(6, 7)], 0.2)
    assert not ok2 and k2 == 0                                            # (0 + 1) / 4 = 0.25 > 0.2: infeasible, threshold -inf


def rows_for(net, loss, rule, alpha, values, ids, feasible=1):
    return [dict(run=net, loss=loss, rule=rule, alpha=alpha, k=0, feasible=feasible, unit=j, unit_id=ids[j], unit_loss=v) for j, v in enumerate(values)]


def test_summary_interval_contains_mean_and_permutation_p_is_exact_for_constant_difference():
    ids = ["a", "b", "c"]
    rows = []
    for net in ("n1", "n2"):
        rows += rows_for(net, "V1", "frame", 0.08, [0.10, 0.10, 0.10], ids)            # ratio 1.25 everywhere
        rows += rows_for(net, "V1", "record", 0.08, [0.04, 0.04, 0.04], ids)           # ratio 0.5 everywhere
    out = U.summarize(rows, n_boot=200)
    fr = [r for r in out if r["kind"] == "interval" and r["rule"] == "frame"][0]
    assert abs(fr["mean_ratio"] - 1.25) < 1e-12 and fr["ci_low"] <= 1.25 <= fr["ci_high"] and fr["nets_above_1"] == 2
    cmp_ = [r for r in out if r["kind"] == "frame_minus_record"][0]
    assert abs(cmp_["mean_ratio"] - 0.75) < 1e-12
    assert cmp_["p_value"] == pytest.approx(2 / 8)                                       # three recordings: only the two all-equal-sign patterns reach |mean|
    assert cmp_["p_holm"] == pytest.approx(2 / 8)                                        # one comparison: Holm leaves p unchanged


def test_infeasible_rows_are_left_out_and_networks_must_share_recordings():
    ids = ["a", "b"]
    rows = rows_for("n1", "V1", "record", 0.04, [0.0, 0.0], ids, feasible=0) + rows_for("n1", "V1", "record", 0.08, [0.02, 0.04], ids)
    assert list(U.matrices(rows)) == [("V1", "record", 0.08)]
    bad = rows_for("n1", "V1", "record", 0.08, [0.02, 0.04], ["a", "b"]) + rows_for("n2", "V1", "record", 0.08, [0.02, 0.04], ["a", "c"])
    with pytest.raises(AssertionError):
        U.matrices(bad)


def test_identity_check_against_the_registered_summary():
    ids = ["a", "b"]
    rows = rows_for("n1", "V1", "record", 0.08, [0.02, 0.04], ids)
    ok = [dict(run="n1", rule="record", alpha="0.08", mean_unit_loss="0.03")]
    assert U.check_against_summary(rows, ok) == 1
    with pytest.raises(SystemExit):
        U.check_against_summary(rows, [dict(run="n1", rule="record", alpha="0.08", mean_unit_loss="0.05")])
