"""Known-answer tests for the data extraction of make_followup_figures (plotting is smoke-tested when matplotlib works)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import make_followup_figures as F  # noqa: E402


def test_masks_from_runs_rebuild_the_maps():
    rows = [dict(dataset="Boreas", frame="f", kind="occ", col="3", row_start="10", row_end="20"),
            dict(dataset="Boreas", frame="f", kind="edge", col="3", row_start="10", row_end="11"),
            dict(dataset="Boreas", frame="g", kind="occ", col="0", row_start="0", row_end="0")]
    m = F.masks_from_runs(rows, "Boreas", "f")
    assert m["occ"].shape == (128, 224) and m["occ"].sum() == 11 and m["edge"].sum() == 2 and m["kept"].sum() == 0 and m["occ"][10:21, 3].all()


def test_per_drive_averages_over_seeds_and_filters_pool_alpha_method():
    base = dict(pool="clear_15", alpha="0.08")
    rows = [dict(base, method="static", drive="a", ratio_clean="1", pfa="0.1"), dict(base, method="static", drive="a", ratio_clean="3", pfa="0.3"),
            dict(base, method="oracle", drive="a", ratio_clean="9", pfa="0.9"), dict(dict(base, pool="clear_10"), method="static", drive="a", ratio_clean="7", pfa="0.7"),
            dict(dict(base, alpha="0.04"), method="static", drive="a", ratio_clean="8", pfa="0.8")]
    t = F.per_drive(rows, ["static"])
    assert set(t) == {"static"} and t["static"]["a"] == pytest.approx((2.0, 0.2))


def test_sorted_series_orders_drives_by_static_loss():
    table = {"static": {"a": (5.0, 0.1), "b": (1.0, 0.1), "c": (3.0, 0.1)}, "trigger_Dt_rho2.0": {"a": (4.0, 0.2), "b": (0.5, 0.2), "c": (2.0, 0.2)},
             "aci_unclipped_d40": {"a": (1.2, 0.3), "b": (0.9, 0.3), "c": (1.1, 0.3)}}
    drives, ser = F.sorted_series(table)
    assert drives == ["b", "c", "a"]
    assert ser["static"] == [1.0, 3.0, 5.0] and ser["trigger_Dt_rho2.0"] == [0.5, 2.0, 4.0] and ser["aci_unclipped_d40"] == [0.9, 1.1, 1.2]


def test_eta_points_order_and_means():
    r = lambda s, d, v, p: dict(setting=s, drive=d, ratio_clean=str(v), pfa=str(p))
    rows = [r("eta_0.05", "a", 2, 0.2), r("static", "a", 4, 0.1), r("static", "b", 2, 0.3), r("eta_0.005", "a", 1, 0.5), r("eta_0.005", "a", 3, 0.5)]
    pts = F.eta_points(rows)
    assert [p[0] for p in pts] == ["static", "eta_0.005", "eta_0.05"]
    assert pts[0][1:] == pytest.approx((3.0, 0.2)) and pts[1][1:] == pytest.approx((2.0, 0.5))


def test_plots_run_on_small_inputs(tmp_path):
    try:
        F._plt()
    except Exception:
        pytest.skip("matplotlib is not usable in this interpreter")
    rows = [dict(dataset="RADIal", frame="f", kind="occ", col="5", row_start="30", row_end="100"),
            dict(dataset="RADIal", frame="f", kind="edge", col="5", row_start="30", row_end="31"),
            dict(dataset="RADIal", frame="f", kind="kept", col="5", row_start="30", row_end="31")]
    F.plot_edge(rows, [dict(dataset="RADIal", frame="f", edge_cells=2, clusters=1, clusters_ge_cmin=1, kept_cells=2)], str(tmp_path / "e.pdf"))
    table = {m: {"d1": (1.0 + i, 0.2), "d2": (2.0 + i, 0.3)} for i, (m, _) in enumerate(F.POLICIES)}
    F.plot_weather(table, [("static", 2.0, 0.17), ("eta_0.02", 1.02, 0.36)], str(tmp_path / "w.pdf"))
    F.plot_weather_column(table, str(tmp_path / "c.pdf"))
    assert (tmp_path / "e.pdf").stat().st_size > 1000 and (tmp_path / "w.pdf").stat().st_size > 1000 and (tmp_path / "c.pdf").stat().st_size > 1000
