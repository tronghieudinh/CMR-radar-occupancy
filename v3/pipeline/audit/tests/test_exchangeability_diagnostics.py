"""Known-answer tests for exchangeability_diagnostics.py (addendum B23)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import exchangeability_diagnostics as X  # noqa: E402


def test_icc1_known_values():
    assert abs(X.icc1([[1.0, 3.0], [2.0, 4.0]]) - (-1 / 3)) < 1e-12          # MSB 1, MSW 2
    assert abs(X.icc1([[1.0, 1.0], [2.0, 2.0], [5.0, 5.0]]) - 1.0) < 1e-12   # replicates equal, units differ: all variance is the unit's


def test_ranks_share_ties_and_spearman_is_one_for_a_monotone_map():
    assert list(X.ranks([3.0, 1.0, 3.0, 2.0])) == [3.5, 1.0, 3.5, 2.0]
    assert abs(X.spearman([1, 2, 3, 4, 5], [10, 20, 35, 80, 90]) - 1.0) < 1e-12
    assert abs(X.spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) + 1.0) < 1e-12


def test_permutation_p_is_exact_for_a_perfect_trend_of_five_units():
    p = X.spearman_permutation_p([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert abs(p - 2 / 120) < 1e-12                                         # the identity and its reverse: 2 of 5! permutations


def test_permutation_p_is_large_without_a_trend_and_small_with_one_for_twelve_units():
    rng = np.random.default_rng(0)
    t = np.arange(12.0)
    assert X.spearman_permutation_p(t, np.array([3, 9, 1, 7, 2, 11, 5, 0, 10, 4, 8, 6.0])) > 0.2        # a fixed scrambled order: rho = 0.17
    assert X.spearman_permutation_p(t, t + 0.01 * rng.normal(size=12)) < 0.001


def test_kendall_w_is_one_for_identical_rankings_and_zero_for_two_reversed():
    x = np.array([[1.0, 10.0, 100.0], [2.0, 20.0, 200.0], [3.0, 30.0, 300.0], [4.0, 40.0, 400.0]])
    assert abs(X.kendall_w(x) - 1.0) < 1e-12
    y = np.array([[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0]])
    assert abs(X.kendall_w(y) - 0.0) < 1e-12


def test_time_of_unit_parses_both_name_forms_and_orders_them():
    a = X.time_of_unit("RECORD@2020-11-21_13.57.07_001463")
    b = X.time_of_unit("RECORD@2020-11-22_08.53.42_004189")
    assert 0 < b - a < 24 and abs((b - a) - (18 + 56 / 60 + 35 / 3600)) < 1e-6   # 18 h 56 min 35 s
    assert X.time_of_unit("boreas-2021-04-08-12-44") > X.time_of_unit("boreas-2021-01-26-10-59")


def test_build_summary_on_a_small_synthetic_table():
    units = ["RECORD@2020-11-21_10.00.00_1", "RECORD@2020-11-21_11.00.00_2", "RECORD@2020-11-21_12.00.00_3", "RECORD@2020-11-21_13.00.00_4"]
    radial = [dict(run=run, loss=loss, rule="record", alpha=str(al), unit_id=u, unit_loss=str(al * (i + 1) / 4))
              for run in ("a", "b", "c") for loss in ("V3a", "V1") for al in (0.08, 0.10) for i, u in enumerate(units)]
    boreas = [dict(held_out=f"boreas-2021-01-0{d}-10-00", seed=str(s), pool="primary_25", tier="record", alpha="0.08", feasible="1",
                   loss_ratio=str(0.2 * d)) for d in (1, 2, 3, 4) for s in (1, 2)]
    rows = {r["set"]: r for r in X.build_summary(radial, boreas)}
    assert set(rows) == {"radial_v3a_rec_a08", "radial_v1_rec_a08", "radial_v1_rec_a10", "boreas_drive_a08"}
    r = rows["radial_v3a_rec_a08"]                         # loss over alpha is (i + 1) / 4 in every network: all variance is the unit's
    assert r["n_units"] == 4 and r["n_replicates"] == 3 and abs(r["icc1"] - 1.0) < 1e-12 and abs(r["kendall_w"] - 1.0) < 1e-12
    assert abs(r["spearman_time"] - 1.0) < 1e-12 and abs(r["p_permutation"] - 2 / 24) < 1e-12
    b = rows["boreas_drive_a08"]                           # four drives, loss rising with the date, the two seeds identical
    assert b["n_units"] == 4 and abs(b["spearman_time"] - 1.0) < 1e-12


def test_write_does_not_overwrite(tmp_path):
    p = X.write(str(tmp_path / "r"), [dict(set="x", n_units=1)])
    q = X.write(str(tmp_path / "r"), [dict(set="x", n_units=1)])
    assert p != q and os.path.exists(q + "_summary.csv")
