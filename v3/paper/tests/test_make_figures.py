"""Known-answer tests for the data extraction of make_figures (plotting itself is smoke-tested when matplotlib works)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import make_figures as F  # noqa: E402


def row(**kw):
    base = dict(run="a", tier="record", alpha="0.08", variant="V1", alpha_veh="", pfa_roi="0.5", veh_miss_pooled="0.1")
    base.update({k: str(v) for k, v in kw.items()})
    return base


def test_pareto_averages_runs_and_picks_the_vehicle_target():
    rows = [row(run="a", pfa_roi=0.4), row(run="b", pfa_roi=0.6), row(variant="V4", alpha_veh=0.10, pfa_roi=0.9),
            row(variant="V4", alpha_veh=0.20, pfa_roi=0.1), row(alpha=0.10, pfa_roi=0.3)]
    p = F.pareto_points(rows)
    assert p["V1"] == [(0.08, pytest.approx(0.5), pytest.approx(0.1)), (0.10, pytest.approx(0.3), pytest.approx(0.1))]
    assert p["V4"] == [(0.08, pytest.approx(0.9), pytest.approx(0.1))]     # only alpha_veh = 0.10 enters


def test_shift_and_plan_points():
    rows = [dict(method="static", alpha="0.08", frac_fallback="0", ratio_clean="0.6", pfa="0.2"),
            dict(method="static", alpha="0.04", frac_fallback="0", ratio_clean="9", pfa="9")]
    assert F.shift_points(rows) == {"static": (0.0, 0.6, 0.2)}
    prow = [dict(tier="record", alpha_c="0.1", planner="astar", method="m", pr_found="0.5", pr_found_and_coll="0.02"),
            dict(tier="frame", alpha_c="0.1", planner="astar", method="m", pr_found="1", pr_found_and_coll="1")]
    assert F.plan_points(prow) == {"m": (0.5, 0.02)}


def test_mc_points_cap_the_bound_and_filter_alpha():
    rows = [dict(lam="0.5", g="0", alpha="0.04", excess="-0.01", bound="1.6"), dict(lam="0.5", g="5", alpha="0.04", excess="-0.02", bound="0.3"),
            dict(lam="0.5", g="5", alpha="0.08", excess="0", bound="0")]
    assert F.mc_points(rows) == {0.5: [(0.0, -0.01, 1.0), (5.0, -0.02, 0.3)]}


def test_system_figure_smoke(tmp_path):
    try:
        F._plt()
    except Exception:
        pytest.skip("matplotlib is not usable in this interpreter")
    F.plot_system(str(tmp_path / "s.pdf"))
    assert (tmp_path / "s.pdf").stat().st_size > 1000


def test_mc_curves_mean_range_and_uncapped_bound():
    rows = [dict(lam="0.5", g="0", alpha="0.04", excess="-0.01", bound="1.6"), dict(lam="0.8", g="0", alpha="0.04", excess="-0.03", bound="1.6"),
            dict(lam="0.5", g="5", alpha="0.04", excess="-0.02", bound="0.3"), dict(lam="0.5", g="0", alpha="0.08", excess="-0.05", bound="1.6")]
    exc, bnd = F.mc_curves(rows)
    assert exc[0.04][0] == (0.0, -0.02, -0.03, -0.01) and exc[0.08] == [(0.0, -0.05, -0.05, -0.05)]
    assert bnd == {0.5: [(0.0, 1.6), (5.0, 0.3)], 0.8: [(0.0, 1.6)]}      # uncapped, smallest alpha only
