"""Known-answer tests of the registered full-range and alternative-split driver."""
import sys

import numpy as np
import pytest

import registered_radial_range_splits as D
import tn1_tn2_radial_val as T
from tests.test_registered_radial import add_test_part
from tests.test_tn1_tn2 import make_run


@pytest.fixture(autouse=True)
def restore_globals():
    yield
    T.SEGMENTED_VAL, T.ROI_M = False, 50.0                     # the module defaults of the main registered run
    T.use_variants("main")


def test_full_mode_sets_the_range_and_makes_v1_equal_v0():
    D.configure("full")
    assert T.ROI_M == 103.0 and all(v["r_max"] == 103.0 for v in T.VARIANTS.values())
    assert T.VARIANTS["V1"] == T.VARIANTS["V0"]
    D.configure("splits")
    assert T.ROI_M == 50.0 and T.VARIANTS["V1"]["r_max"] == 50.0 and T.VARIANTS["V0"]["r_max"] == 103.0


def test_far_obstacle_and_far_vehicle_count_only_in_full_mode(tmp_path):
    y = np.zeros((T.ROWS, T.COLS), np.uint8); y[200:204, 50:56] = 1          # rows 200-203: about 80 m
    s = np.full(y.shape, -5.0); g = np.array([-np.inf, 0.0, np.inf])
    D.configure("splits")
    near = T.frame_stats(s, y, T.frame_weights(y), g)["miss_roi"]
    D.configure("full")
    far = T.frame_stats(s, y, T.frame_weights(y), g)["miss_roi"]
    assert np.isnan(near).all() and far[1] == 1.0 and far[0] == 0.0 and far[2] == 1.0   # no occupied cell within 50 m; all missed at 0
    (tmp_path / "l.csv").write_text("numSample,radar_R_m,radar_A_deg,dataset,Difficult\n7,60.0,0,RECORD@x,0.0\n")  # overwrite-ok: temporary test folder
    assert T.read_vehicles(str(tmp_path / "l.csv")) != {}
    D.configure("splits")
    assert T.read_vehicles(str(tmp_path / "l.csv")) == {}


def test_work_full_has_no_scored_rows_and_equal_v0_v1(tmp_path):
    run, lab_csv = make_run(tmp_path)
    add_test_part(tmp_path, run, lab_csv)
    alphas = {"record": [0.3], "sub15": [0.3], "sub10": [0.3]}
    tn2, g12, osr, ltr = D.work(("full", run, lab_csv, alphas, [0.3], False))
    assert osr == [] and ltr == [] and g12
    k = {v: next(x["k"] for x in tn2 if x["variant"] == v and x["tier"] == "record") for v in ("V0", "V1")}
    assert k["V0"] == k["V1"]


def test_work_splits_matches_the_main_driver(tmp_path):
    run, lab_csv = make_run(tmp_path)
    add_test_part(tmp_path, run, lab_csv)
    alphas = {"record": [0.3], "sub15": [0.3], "sub10": [0.3]}
    tn2, g12, osr, ltr = D.work(("splits", run, lab_csv, alphas, [0.3], False))
    import registered_radial as RR
    ref_tn2, ref_g12 = RR.evaluate_run(run, T.read_vehicles(lab_csv), alphas, [0.3])
    key = lambda r: (r["variant"], r["tier"], r["alpha"])           # noqa: E731
    assert {key(r): r["k"] for r in tn2} == {key(r): r["k"] for r in ref_tn2} and osr


def test_guard_refuses_without_a_freeze_tag(tmp_path, monkeypatch):
    run, lab_csv = make_run(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "full", "--runs", run, "--labels_csv", lab_csv, "--out", str(tmp_path / "o"),
                                      "--freeze_tag", "no-such-tag"])
    with pytest.raises(SystemExit):
        D.main()
    assert not (tmp_path / "o").exists()


def interleave_val(run):
    """Rewrite the validation part so that each recording appears in two non-adjacent segments of 10 frames (A1 B1 A2 B2 ...)."""
    ids = [l.strip() for l in open(f"{run}/frame_ids_val.txt") if l.strip()]
    per = 20
    order = []
    for pair in range(0, len(ids) // per, 2):                    # recordings pair, pair+1: A1 B1 A2 B2
        a, b = pair * per, (pair + 1) * per
        order += list(range(a, a + 10)) + list(range(b, b + 10)) + list(range(a + 10, a + 20)) + list(range(b + 10, b + 20))
    for nm in ("val_logits", "val_labels"):
        np.save(f"{run}/{nm}.npy", np.load(f"{run}/{nm}.npy")[order])
    open(f"{run}/frame_ids_val.txt", "w").write("\n".join(ids[i] for i in order))  # overwrite-ok: temporary test folder
    return order


def test_segmented_validation_recordings_are_single_units(tmp_path):
    run, lab_csv = make_run(tmp_path)                           # 6 recordings of 20 frames
    order = interleave_val(run)
    veh = T.read_vehicles(lab_csv)
    with pytest.raises(ValueError):
        T.prep_run(run, veh)                                    # the main registered run still demands contiguous recordings
    D.configure("splits")
    P = T.prep_run(run, veh)
    assert len(P["slices"]) == 6 and all(len(u) == 2 for u in P["slices"])           # 6 recordings, each of two segments
    units = T.make_units(P["slices"], "record")
    assert len(units) == 6
    # known answer: the record unit curve is the mean over the 20 frames of the recording, whatever their order
    u0 = T.unit_frames(units[0]); assert len(u0) == 20 and set(order[i] for i in u0) == set(range(20))
    assert T.make_units(P["slices"], "sub10") == []                                   # segments of 10 frames are shorter than L = 20
    # known answer: gap 10, L = 20; no sub-block spans two segments; segments shorter than L are dropped
    sl = [[(0, 30), (100, 130)], [(200, 260)]]
    assert T.make_units(sl, "sub10") == [(0, 20), (100, 120), (200, 220), (230, 250)]
    rows = T.eval_split(P, run, 0, P["slices"][:4], P["slices"][4:], {"record": [0.3], "sub15": [], "sub10": []}, [0.2])
    assert rows and rows[0]["n_units"] == 4 and rows[0]["feasible"] == 1


def test_pair_units_behave_as_before(tmp_path):
    run, lab_csv = make_run(tmp_path)
    D.configure("full"); D.configure("splits")
    P = T.prep_run(run, T.read_vehicles(lab_csv))
    assert P["slices"] == T.rec_slices(P["ids"]) or all(len(u) == 1 for u in P["slices"])
    assert T.make_units(T.rec_slices(P["ids"]), "sub10") == T.make_units([[s] for s in T.rec_slices(P["ids"])], "sub10")
