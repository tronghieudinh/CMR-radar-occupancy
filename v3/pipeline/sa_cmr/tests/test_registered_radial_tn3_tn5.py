"""Known-answer tests for the registered RADIal TN3 and TN5 drivers (synthetic run with a segmented test part)."""
import numpy as np

import registered_radial as RR
import registered_radial_tn3_tn5 as R35
import tn1_tn2_radial_val as T
from tests.test_registered_radial import add_test_part
from tests.test_tn1_tn2 import make_run


def build(tmp_path):
    run, lab = make_run(tmp_path, recs=6, per=20)
    ids_t, lg_t, lab_t = add_test_part(tmp_path, run, lab)
    P = RR.concat_parts(T.prep_run(run, {}, part="val"), T.prep_run(run, {}, part="test"))
    return run, P, ids_t, lg_t, lab_t


def test_tn3_unit_losses_match_a_direct_computation(tmp_path):
    run, P, ids_t, lg_t, lab_t = build(tmp_path)
    rows = R35.tn3_rows(P, "r", [0.3])
    assert {r["rule"] for r in rows} == set(R35.RULES) and all(r["n_test_units"] == 4 for r in rows)
    rec = next(r for r in rows if r["rule"] == "record")
    assert rec["n_units"] == 6
    roi = (T.RANGE_M <= T.ROI_M)[:, None]
    def frame_loss(i):                                  # uniform loss V1: share of occupied ROI cells below the threshold
        occ = (lab_t[i] > 0) & roi
        return float(np.mean(lg_t[i][occ] < T.GRID[rec["k"]])) if occ.any() else 0.0
    # test recordings: frames 0-9 and 20-29 (T0), 10-19 and 30-39 (T1), 40-49 and 60-69 (T2), 50-59 and 70-79 (T3)
    groups = [list(range(0, 10)) + list(range(20, 30)), list(range(10, 20)) + list(range(30, 40)),
              list(range(40, 50)) + list(range(60, 70)), list(range(50, 60)) + list(range(70, 80))]
    per = np.array([np.mean([frame_loss(i) for i in g]) for g in groups])
    assert abs(rec["mean_unit_loss"] - per.mean()) < 1e-9 and abs(rec["unit_violation_rate"] - np.mean(per > 0.3 + 1e-12)) < 1e-12
    fr = next(r for r in rows if r["rule"] == "frame")
    assert fr["n_units"] == 120


def test_subset_keeps_alignment_of_units_and_frames(tmp_path):
    run, P, *_ = build(tmp_path)
    n_val = 120
    keep = np.concatenate([np.arange(0, n_val, 20), n_val + np.arange(0, 80, 20)])
    S = R35.subset_frames(P, keep, n_val, 20)
    assert S["slices"] == [(i, i + 1) for i in range(6)] and S["cur"]["V1"].shape[0] == 10
    # stride 20 on the 80 test frames keeps frames 0, 20, 40, 60: recordings T0 (segments 0-9, 20-29) and T2 (40-49, 60-69) keep two each,
    # T1 and T3 keep none and disappear; each kept frame is its own one-frame segment at the shifted position
    assert S["test_units"] == [[(6, 7), (7, 8)], [(8, 9), (9, 10)]]

def test_tn5_runs_end_to_end_on_a_sampled_toy_run(tmp_path):
    run, *_ = build(tmp_path)
    r3, r5 = R35.work((run, [0.3], [0.5], 0.1, (9.0, 25.0, 3.0), ("astar",), 20, True, 1))
    assert {r["method"] for r in r5} == {"cost_map_only", "fixed_g0", "global_H", "corridor_K", "corridor_KG", "direct_ltt"}
    assert {r["tier"] for r in r5} == {"record", "frame"} and all(r["planner"] == "astar" for r in r5)
    rec = [r for r in r5 if r["tier"] == "record"]
    assert all(r["n_units"] == 6 for r in rec)
    by = {r["method"]: r for r in rec}
    assert by["cost_map_only"]["pr_found"] == 1.0 and by["global_H"]["pfa_roi"] >= by["corridor_KG"]["pfa_roi"] - 1e-12
    assert len(r3) == len(R35.RULES)
