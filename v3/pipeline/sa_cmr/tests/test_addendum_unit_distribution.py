"""Known-answer tests for the unit-level distribution of addendum B39b."""
import numpy as np
import pytest

import addendum_unit_distribution as U


def test_describe_known_values():
    a = {"n1": np.array([0.0, 0.5, 1.0, 1.5, 2.0]), "n2": np.array([0.0, 0.5, 1.0, 1.5, 2.0])}
    r = U.describe(a, "x")
    assert r["mean"] == pytest.approx(1.0) and r["median"] == pytest.approx(1.0) and r["min"] == 0.0 and r["max"] == 2.0
    assert r["sd"] == pytest.approx(np.std([0, .5, 1, 1.5, 2], ddof=1)) and r["q25"] == pytest.approx(0.5) and r["q90"] == pytest.approx(1.8)
    assert r["share_units_over1_pairs"] == pytest.approx(0.4) and r["n_units_mean_over1"] == 2


def test_median_not_above_mean_flag():
    r = U.describe({"n": np.array([0.1, 0.1, 0.1, 3.0])}, "skew")
    assert r["median_le_mean"] == 1


def test_radial_groups_divide_by_alpha_and_order_by_unit():
    rows = [dict(run="a", rule="record", loss="V3a", alpha="0.08", unit_id=u, unit_loss=str(v)) for u, v in (("b", 0.04), ("a", 0.08))]
    g = U.radial_groups(rows, "record", "V3a", 0.08)
    assert list(g["a"]) == [pytest.approx(1.0), pytest.approx(0.5)]


def test_identity_check_stops_on_a_difference():
    g = {"a": np.array([0.5, 1.5])}
    reg = [dict(run="a", variant="V3a", tier="record", split="0", alpha="0.08", alpha_veh="", k="5")]
    rows = [dict(run="a", rule="record", loss="V3a", alpha="0.08", k="5")] * 2
    assert U.check_radial(g, reg, "V3a", 0.08, "record", rows) == 1
    reg[0]["k"] = "6"
    with pytest.raises(SystemExit):
        U.check_radial(g, reg, "V3a", 0.08, "record", rows)


def test_boreas_groups_take_only_the_drive_rule_of_the_pool():
    rows = [dict(pool="unseen_15", variant=v, alpha="0.08", seed="1", held_out=d, loss_ratio=str(x))
            for v, d, x in (("crc_drive", "d2", 0.4), ("crc_drive", "d1", 0.2), ("crc_frame", "d1", 9.0))]
    assert list(U.boreas_groups(rows, "unseen_15", 0.08)[1]) == [0.2, 0.4]
