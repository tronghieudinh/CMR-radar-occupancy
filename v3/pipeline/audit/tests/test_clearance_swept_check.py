"""Known-answer tests for clearance_swept_check.py (addendum B24)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import clearance_swept_check as Q  # noqa: E402


def test_segment_cells_of_a_straight_a_diagonal_and_a_two_cell_jump():
    assert Q.segment_cells((0, 0), (1, 0)) == {(0, 0), (1, 0)}
    assert Q.segment_cells((0, 0), (1, 1)) == {(0, 0), (1, 1), (0, 1), (1, 0)}            # through the shared corner: both neighbours
    assert Q.segment_cells((0, 0), (1, 2)) == {(0, 0), (0, 1), (1, 1), (1, 2)}            # lateral jump of two cells


def test_swept_collision_catches_what_the_cell_check_misses():
    occ = np.zeros((4, 4), bool)
    occ[0, 1] = True                                                                      # beside a diagonal step
    path = [(0, 0), (1, 1), (2, 1)]
    assert not occ[tuple(zip(*path))].any()                                               # no path cell is occupied
    assert Q.swept_collides(path, occ)                                                    # the diagonal step touches the corner cell
    assert not Q.swept_collides([(0, 0), (1, 0), (2, 0)], occ)


def test_collides_within_uses_the_euclidean_distance_in_metres():
    occ = np.zeros((9, 9), bool)
    occ[4, 4] = True
    dist = Q.distance_to_occupied(occ, 0.5)
    assert dist[4, 4] == 0 and abs(dist[4, 6] - 1.0) < 1e-12 and abs(dist[5, 5] - 0.5 * 2 ** 0.5) < 1e-12
    assert Q.collides_within([(4, 6)], dist, 1.0) and not Q.collides_within([(4, 6)], dist, 0.9)
    assert not Q.collides_within([(0, 0)], dist, 0.0)
    assert not np.isfinite(Q.distance_to_occupied(np.zeros((3, 3), bool), 0.5)).any()


def test_first_crossing_grows_with_the_clearance_on_a_small_scene():
    import g4_planning as G4
    n = 40
    K = np.zeros((n, n), bool); K[:, 15:25] = True
    S = np.zeros_like(K); S[:2, 15:25] = True
    G = np.zeros_like(K); G[-2:, 15:25] = True
    sc = np.full((n, n), -20.0)
    occ = np.zeros((n, n), bool); occ[20, 20] = True; sc[20, 20] = -3.0                  # one occupied cell scored -3
    sc[20, 19] = -10.0                                                                   # the cell beside it is scored lower
    k0 = Q.first_crossing_kt(sc, occ, K, S, G, 0.0, "astar")
    k1 = Q.first_crossing_kt(sc, occ, K, S, G, 0.5, "astar")
    assert G4.CGRID[k0] > -3.0 and G4.CGRID[k1] > -10.0                                  # crossing just above the score of the cell that is hit
    assert k1 <= k0                                                                      # the dilated obstacle is hit at a threshold no higher


def test_write_csv_does_not_overwrite(tmp_path):
    p = Q.write_csv(str(tmp_path / "a.csv"), [dict(x=1)])
    q = Q.write_csv(str(tmp_path / "a.csv"), [dict(x=1)])
    assert p != q and os.path.exists(q)
