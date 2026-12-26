"""Known-answer tests for the registered Boreas online driver."""
import numpy as np
import pytest

import g3_boreas as G
import registered_boreas as RB
import registered_boreas_tn4 as TN
from tests.test_registered_boreas import write_part, CFG

D_CLEAR = ["boreas-2021-03-02-13-38", "boreas-2021-03-23-12-43"]
D_WEATHER = {"boreas-2021-01-26-10-59": "snow", "boreas-2021-06-29-18-53": "shift_or_rain"}


def make_exports(tmp, frames=48):
    roots = [str(tmp / "r1"), str(tmp / "r2")]
    for i, d in enumerate(D_CLEAR):
        write_part(f"{roots[0]}/{d}/seed2026", "test", d, frames, 40 + i)
    for i, d in enumerate(D_WEATHER):
        write_part(f"{roots[1]}/{d}/seed2026", "test", d, frames, 50 + i, shift=0.5 * i)
    return roots


def test_drive_lists_follow_the_config():
    clear, sens, weather = TN.drive_lists(CFG)
    assert len(clear) == 15 and len(sens) == 10 and len(weather) == 10 + 3 + 2
    assert set(weather.values()) == {"shift_or_rain", "snow", "low_light"} and not set(clear) & set(weather)
    assert weather["boreas-2021-04-15-18-55"] == "low_light" and weather["boreas-2020-12-04-14-00"] == "snow"


def test_find_export_searches_all_roots(tmp_path):
    roots = make_exports(tmp_path)
    assert TN.find_export(roots, D_CLEAR[0], 2026).startswith(roots[0])
    assert TN.find_export(roots, "boreas-2021-06-29-18-53", 2026).startswith(roots[1])
    with pytest.raises(FileNotFoundError):
        TN.find_export(roots, D_CLEAR[0], 2027)


def test_calibration_units_are_cut_inside_each_drive(tmp_path):
    roots = make_exports(tmp_path)
    curves = {d: RB.load_curves(TN.find_export(roots, d, 2026), "test", 4) for d in D_CLEAR}   # 12 kept frames per drive
    cal = TN.assemble_cal(curves, D_CLEAR, 4)                                                    # block = 10 kept frames
    assert cal["units"].shape[0] == 2 and cal["loss"].shape[0] == 24
    manual = np.stack([curves[d]["loss"][:10, :G.KF + 1].mean(0) for d in D_CLEAR])
    assert np.allclose(cal["units"], manual)


def test_rows_match_a_direct_run_and_carry_the_labels(tmp_path):
    roots = make_exports(tmp_path)
    cal_c = {d: RB.load_curves(TN.find_export(roots, d, 2026), "test", 4) for d in D_CLEAR}
    st_c = {d: RB.load_curves(TN.find_export(roots, d, 2026), "test", 1) for d in D_WEATHER}
    rows = TN.tn4_rows(cal_c, st_c, {"clear_15": D_CLEAR, "clear_10": D_CLEAR[:1]}, D_WEATHER, 2026, [0.3], 4)
    assert {r["pool"] for r in rows} == {"clear_15", "clear_10"} and {r["weather_class"] for r in rows} == {"snow", "shift_or_rain"}
    direct = G.run_methods(TN.assemble_cal(cal_c, D_CLEAR, 4), st_c["boreas-2021-01-26-10-59"], 0.3)
    want = next(r for r in direct if r["method"] == "static")
    got = next(r for r in rows if r["method"] == "static" and r["pool"] == "clear_15" and r["drive"] == "boreas-2021-01-26-10-59")
    assert got["ratio_clean"] == want["ratio_clean"] and got["pfa"] == want["pfa"] and got["seed"] == 2026
    assert all(r["within_bound"] == 1 for r in rows if r["method"].startswith("aci_unclipped"))
    s = TN.summarise(rows)
    assert {x["method"] for x in s} >= {"static", "oracle", "aci_unclipped_d40"} and all("within_bound_rate" in x for x in s if x["method"].startswith("aci_unclipped"))
