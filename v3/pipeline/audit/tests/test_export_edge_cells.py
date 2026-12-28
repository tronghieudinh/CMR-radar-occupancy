"""Known-answer tests for the edge-cell export of addendum B35d."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import export_edge_cells as E  # noqa: E402

RANGE = (np.arange(40) + 0.5) * 2.0          # 40 rows of 2 m: rows 0-24 are inside 50 m


def test_edge_cells_are_the_first_two_occupied_cells_per_column_inside_the_roi():
    lab = np.zeros((40, 6), np.uint8)
    lab[10:20, 1:4] = 1                       # block of 3 columns: edge = rows 10-11 in each column -> 6 cells
    lab[5:8, 5] = 1                           # a single column: 2 edge cells, one cluster of 2
    lab[30:35, 0] = 1                         # beyond 50 m (row 30 -> 61 m): no edge cell
    occ, edge, kept = E.edge_masks(lab, RANGE)
    assert edge.sum() == 8 and edge[10:12, 1:4].all() and not edge[12:, 1:4].any() and edge[5:7, 5].all() and not edge[30:, 0].any()
    assert occ.sum() == 30 + 3 + 5
    assert kept.sum() == 8                    # both clusters have >= 2 cells
    lab2 = np.zeros((40, 6), np.uint8); lab2[10, 2] = 1                      # one occupied cell: a cluster of 1 < c_min
    _, e2, k2 = E.edge_masks(lab2, RANGE)
    assert e2.sum() == 1 and k2.sum() == 0


def test_runs_and_pick_follow_the_rule():
    assert E.runs(np.array([0, 1, 1, 0, 1, 0, 0, 1, 1], bool)) == [(1, 2), (4, 4), (7, 8)] and E.runs(np.zeros(5, bool)) == []
    cand = [(5, "e", 4), (1, "a", 0), (3, "c", 2), (2, "b", 1), (4, "d", 3)]
    assert [c[1] for c in E.pick(cand, (0.1, 0.5, 0.9))] == ["a", "c", "d"]       # positions floor(q * 4): 0, 2, 3
    assert [c[1] for c in E.pick(cand + [(1, "a0", 9)], (0.0,))] == ["a"]         # ties by frame id: (1, "a") < (1, "a0")


def test_export_frame_rows_reconstruct_the_masks():
    lab = np.zeros((40, 6), np.uint8); lab[10:20, 1:4] = 1
    rows, info = E.export_frame("RADIal", "f0", lab, RANGE)
    assert info["edge_cells"] == 6 and info["clusters"] == 1 and info["clusters_ge_cmin"] == 1 and info["kept_cells"] == 6
    occ = np.zeros((40, 6), bool)
    for r in rows:
        if r["kind"] == "occ":
            occ[r["row_start"]:r["row_end"] + 1, r["col"]] = True
    assert np.array_equal(occ, lab > 0)
