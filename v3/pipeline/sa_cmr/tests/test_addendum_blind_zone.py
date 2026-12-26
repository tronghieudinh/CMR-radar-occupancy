"""Known-answer tests of the blind-zone addendum: cut-off 0 reproduces the registered cell metrics, a larger cut-off removes the near rows."""
import numpy as np

import addendum_blind_zone as A
import registered_radial as R
import tn1_tn2_radial_val as T
from tests.test_registered_radial import add_test_part
from tests.test_tn1_tn2 import make_run


def test_cutoff_zero_reproduces_the_registered_metrics(tmp_path):
    run, lab_csv = make_run(tmp_path)
    add_test_part(tmp_path, run, lab_csv)
    alphas = {"record": [0.3], "sub15": [0.3], "sub10": [0.3]}
    rows, _ = R.evaluate_run(run, T.read_vehicles(lab_csv), alphas, [0.3])
    r = next(x for x in rows if x["variant"] == "V1" and x["tier"] == "record")
    m = A.cell_metrics(run, [r["k"]], [0.0])
    assert abs(m[(r["k"], 0.0)][0] - r["pm_roi"]) < 1e-9 and abs(m[(r["k"], 0.0)][1] - r["pfa_roi"]) < 1e-9


def test_cutoff_removes_near_cells_known_answer(tmp_path):
    d = tmp_path / "run"; d.mkdir()
    lab = np.zeros((1, T.ROWS, T.COLS), np.uint8); lab[0, :10, :] = 1; lab[0, 60:70, :] = 1      # rows 0-9 (< 4 m) and 60-69 (about 24-28 m)
    lg = np.full(lab.shape, 5.0, np.float32); lg[0, :10, :] = -5.0                                 # the near occupied cells are missed
    np.save(d / "test_logits.npy", lg); np.save(d / "test_labels.npy", lab)
    k = int(np.searchsorted(T.GRID, 0.0))
    m = A.cell_metrics(str(d), [k], [0.0, 9.0])
    near = 10 / 20                                                                               # half of the occupied cells in the ROI are the near ones
    assert abs(m[(k, 0.0)][0] - near) < 1e-12 and m[(k, 9.0)][0] == 0.0
    assert m[(k, 0.0)][1] == 1.0 and m[(k, 9.0)][1] == 1.0                                       # every free cell scores 5, above the threshold 0


def test_two_threshold_rule_is_skipped(tmp_path):
    f = tmp_path / "rows.csv"
    f.write_text("run,variant,tier,alpha,k\nr,V1,record,0.1,5\nr,crc_rangebin,frame,0.1,7\n")  # overwrite-ok: temporary test file
    assert [r["variant"] for r in A.read_rows([str(f)])] == ["V1"]
