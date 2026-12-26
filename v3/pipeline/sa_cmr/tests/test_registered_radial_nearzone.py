"""Known-answer tests of the near-zone sensitivity analysis."""
import numpy as np
import pytest

import addendum_blind_zone as A
import registered_radial as RR
import registered_radial_nearzone as N
import tn1_tn2_radial_val as T
from tests.test_registered_radial import add_test_part
from tests.test_tn1_tn2 import make_run


@pytest.fixture(autouse=True)
def restore():
    yield
    N.configure(0.0)
    T.read_vehicles = N._read_vehicles


def test_rows_closer_than_r_min_leave_the_loss_and_the_metrics():
    y = np.zeros((T.ROWS, T.COLS), np.uint8); y[:10, :] = 1; y[100:104, 50:60] = 1          # near block (about 0-4 m) and an obstacle at about 40 m
    w0 = T.frame_weights(y)["V1"]
    assert w0[:10].sum() > 0
    N.configure(9.0)
    w1 = T.frame_weights(y)["V1"]
    assert w1[:22].sum() == 0 and abs(w1.sum() - 1.0) < 1e-12 and w1[100:104].sum() == pytest.approx(1.0)   # rows 0-21 are closer than 9 m
    s = np.full(y.shape, -5.0); g = np.array([-np.inf, 0.0, np.inf])
    st = T.frame_stats(s, y, T.frame_weights(y), g)
    assert st["miss_roi"][1] == 1.0                                                           # only the 40 m cells count and all are missed
    N.configure(0.0)
    assert T.frame_weights(y)["V1"][:10].sum() > 0 and np.array_equal(T.RANGE_M, N._ORIGINAL_RANGE)


def test_near_vehicles_are_dropped(tmp_path):
    (tmp_path / "l.csv").write_text("numSample,radar_R_m,radar_A_deg,dataset,Difficult\n1,5.0,0,RECORD@x,0.0\n2,20.0,0,RECORD@x,0.0\n")  # overwrite-ok: temporary test file
    N.configure(9.0)
    assert list(T.read_vehicles(str(tmp_path / "l.csv"))) == ["RECORD@x_000002"]
    N.configure(0.0)
    T.read_vehicles = N._read_vehicles
    assert len(T.read_vehicles(str(tmp_path / "l.csv"))) == 2


def test_zero_r_min_reproduces_the_registered_driver_and_nine_matches_the_addendum_metrics(tmp_path):
    run, lab_csv = make_run(tmp_path)
    add_test_part(tmp_path, run, lab_csv)
    alphas = {"record": [0.3], "sub15": [0.3], "sub10": [0.3]}
    N.configure(0.0)
    ref, _ = RR.evaluate_run(run, T.read_vehicles(lab_csv), alphas, [0.3])
    tn2, _, _, _ = N.work((run, lab_csv, alphas, [0.3], 0.0))
    key = lambda r: (r["variant"], r["tier"], r["alpha"], r["alpha_veh"])                      # noqa: E731
    assert {key(r): (r["k"], r["pm_roi"]) for r in tn2} == {key(r): (r["k"], r["pm_roi"]) for r in ref}
    tn2_9, _, _, _ = N.work((run, lab_csv, alphas, [0.3], 9.0))
    r = next(x for x in tn2_9 if x["variant"] == "V1" and x["tier"] == "record")
    N.configure(0.0)
    m = A.cell_metrics(run, [r["k"]], [9.0])                                                   # the independent implementation of the same domain
    assert abs(m[(r["k"], 9.0)][0] - r["pm_roi"]) < 1e-9 and abs(m[(r["k"], 9.0)][1] - r["pfa_roi"]) < 1e-9
