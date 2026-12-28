"""Known-answer tests for the vehicle detection analysis of addendum B35a (synthetic score maps)."""
import numpy as np
import pytest

import addendum_radial_vehicle_detection as A
import sa_cmr_core as C
import tn1_tn2_radial_val as T


def test_window_values_match_the_maximum_rule_of_the_core_including_borders():
    rg = np.random.default_rng(1)
    s = rg.normal(size=(20, 30))
    for (r, c) in [(10, 15), (0, 0), (19, 29), (1, 28)]:
        w = A.window_values(s, r, c)
        assert w.max() == C.extract_vehicle_max_scores(s, np.array([[r, c]]), 5)[0]
    assert A.window_values(s, 10, 15).size == 25 and A.window_values(s, 0, 0).size == 9


def test_vehicle_table_coverage_and_hit_follow_the_threshold():
    k = 800                                              # GRID[800] is the threshold
    g = T.GRID[k]
    s = np.full((256, 224), g - 1.0)
    s[100:102, 50:55] = g + 1.0                          # 2 of the 5 rows of the window around (100, 52): 10 of 25 cells declared
    logits = [s]
    recs = A.vehicle_table(logits, ["f0"], {"f0": [(100, 52), (200, 10)]}, range(1), {"V3a": k})
    assert recs[0]["cov_V3a"] == pytest.approx(10 / 25) and recs[0]["hit_V3a"] is True
    assert recs[1]["cov_V3a"] == 0.0 and recs[1]["hit_V3a"] is False
    assert recs[0]["range_m"] == pytest.approx(T.RANGE_M[100])


def test_band_rows_order_of_definitions_and_bands():
    recs = [dict(frame="a", range_m=10.0, max_score=1.0, cov_V3a=0.04, hit_V3a=True),
            dict(frame="b", range_m=20.0, max_score=1.0, cov_V3a=0.3, hit_V3a=True),
            dict(frame="c", range_m=40.0, max_score=1.0, cov_V3a=0.6, hit_V3a=True),
            dict(frame="d", range_m=45.0, max_score=-1.0, cov_V3a=0.0, hit_V3a=False),
            dict(frame="e", range_m=50.07, max_score=1.0, cov_V3a=0.9, hit_V3a=True)]   # the last annotated row lies just beyond 50 m
    rows = {r["band"]: r for r in A.band_rows(recs, "run", "V3a")}
    assert rows["all"]["n_vehicles"] == 5 and rows["all"]["miss_max"] == pytest.approx(0.2)
    assert rows["all"]["miss_cov25"] == pytest.approx(0.4) and rows["all"]["miss_cov50"] == pytest.approx(0.6)
    assert rows["all"]["miss_max"] <= rows["all"]["miss_cov25"] <= rows["all"]["miss_cov50"]          # deterministic order (prediction V1)
    assert rows["0-15"]["n_vehicles"] == 1 and rows["15-30"]["n_vehicles"] == 1 and rows["30-50"]["n_vehicles"] == 3
    assert rows["30-50"]["miss_max"] == pytest.approx(1 / 3)


def test_identity_check_against_registered_rows():
    rows = [dict(run="r", rule="V3a", band="all", miss_max=0.4), dict(run="r", rule="V4", band="all", miss_max=0.1), dict(run="r", rule="V3a", band="0-15", miss_max=0.9)]
    reg = [dict(run="r", tier="record", alpha="0.08", variant="V3a", split="0", alpha_veh="", veh_miss_pooled="0.4"),
           dict(run="r", tier="record", alpha="0.08", variant="V4", split="0", alpha_veh="0.1", veh_miss_pooled="0.1"),
           dict(run="r", tier="record", alpha="0.08", variant="V4", split="0", alpha_veh="0.15", veh_miss_pooled="0.05")]
    assert A.check_identity(rows, reg) == 2
    reg[0]["veh_miss_pooled"] = "0.4000001"
    with pytest.raises(SystemExit):
        A.check_identity(rows, reg)
