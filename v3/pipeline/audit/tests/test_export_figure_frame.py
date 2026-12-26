"""Known-answer tests for export_figure_frame.py (addendum B19)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import export_figure_frame as E  # noqa: E402


def test_select_frame_takes_the_median_by_count_then_id_among_vehicle_frames():
    ids = ["a", "b", "c", "d", "e", "f"]
    counts = [5, 1, 3, 3, 9, 0]
    # candidates (vehicle recordings) are a..e; sorted by (count, id): b(1), c(3), d(3), a(5), e(9); position (5 - 1) // 2 = 2 -> d
    assert E.select_frame(counts, ids, [True, True, True, True, True, False]) == 3
    # four candidates: b(1), c(3), d(3), a(5); position (4 - 1) // 2 = 1 -> c
    assert E.select_frame(counts, ids, [True, True, True, True, False, False]) == 2
    # a tie in the count goes by id: c and d both 3 -> c comes first
    assert E.select_frame([3, 3], ["d", "c"], [True, True]) == 1                  # sorted c, d; position 0 -> "c" (index 1)
    assert E.select_frame([3, 3, 3], ["d", "c", "e"], [True, True, True]) == 0    # sorted c, d, e; position 1 -> "d" (index 0)


def test_partial_cover_share_counts_only_components_that_the_mask_touches():
    occ = np.zeros((12, 12), bool)
    occ[1:4, 1:4] = True                     # component A, 9 cells
    occ[8:11, 8:11] = True                   # component B, 9 cells, never declared
    mask = np.zeros_like(occ)
    mask[1, 1] = True                        # one declared cell in A
    assert abs(E.partial_cover_share(mask, occ) - 8 / 9) < 1e-12
    assert E.partial_cover_share(np.zeros_like(occ), occ) == 0.0
    assert E.partial_cover_share(occ.copy(), occ) == 0.0     # everything declared


def test_os_cfar_masks_the_inside_of_an_extended_object_but_not_a_point():
    s = np.zeros((40, 40))
    s[10:25, 10:25] = 1.0                    # 15 x 15 block: the reference ring of its centre lies inside it
    s[33, 33] = 1.0                          # an isolated cell
    sc = E.OS.os_cfar_scores(s)
    assert abs(sc[17, 17]) < 1e-12           # background equals the cell: score 0, the centre of the block is not declared
    assert abs(sc[33, 33] - 1.0) < 1e-12     # background 0: the point keeps its full score


def test_threshold_indices_map_to_the_grids():
    g_joint, g_os, g_cor = E.thresholds_from_indices(1, 0, len(E.G4.CGRID) - 1)
    assert g_joint == -20.0 and g_os == -np.inf and g_cor == np.inf


def test_export_on_a_synthetic_run_uses_the_rule_and_a_vehicle_recording(tmp_path):
    n, rows, cols = 6, 256, 224
    run = tmp_path / "run"; run.mkdir()
    lg = np.full((n, rows, cols), -5.0, np.float32)
    lb = np.zeros((n, rows, cols), np.uint8)
    ids = [f"RECORD@recA_{i:06d}" for i in range(4)] + [f"RECORD@recB_{i:06d}" for i in range(2)]
    for i, w in enumerate([1, 2, 3, 4, 1, 1]):      # occupied patch of 1 x w cells in front of the vehicle (rows 30, cols 110 ...)
        lb[i, 30, 110:110 + w] = 1
        lg[i, 30, 110:110 + w] = 3.0
    np.save(run / "test_logits.npy", lg); np.save(run / "test_labels.npy", lb)
    (run / "frame_ids_test.txt").write_text("\n".join(ids) + "\n")   # overwrite-ok: new temporary test file
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("dataset,numSample,radar_R_m,radar_A_deg\nRECORD@recA,1,20.0,0.0\n")   # overwrite-ok: new temporary test file
    out = str(tmp_path / "frame")
    prefix, meta = E.export(str(run), str(csv_path), k_joint=900, k_os=900, k_corridor=len(E.G4.CGRID) // 2, out=out)
    assert meta["n_candidates"] == 4                       # only the frames of the recording with a vehicle
    assert meta["frame_id"].startswith("RECORD@recA")      # the recording without a vehicle is never chosen
    rows = [l.split(",") for l in open(prefix + ".csv").read().split("\n")[1:] if l]
    codes = np.array([int(r[3]) for r in rows])
    assert len(rows) == 7450 and (codes & 2).any() and (codes & 4).any() and (codes & 8).any()   # cells inside the field of view; K, S, G present
    import json
    j = json.load(open(prefix + ".json"))
    assert j["frame_id"] == meta["frame_id"] and len(j["thresholds"]) == 4 and j["thresholds"][0] == 0.0
    again, _ = E.export(str(run), str(csv_path), 900, 900, len(E.G4.CGRID) // 2, out)
    assert again != prefix and os.path.exists(prefix + ".csv")      # existing files are never overwritten
