"""Known-answer tests for edge_clusters."""
import numpy as np

import edge_clusters as E

RNG = (np.arange(100) + 0.5) * 50.0 / 100


def test_one_block_is_one_cluster_and_two_apart_are_two():
    y = np.zeros((100, 60), np.uint8)
    y[30:40, 10:20] = 1
    assert E.edge_cluster_sizes(y, RNG).tolist() == [20]               # two edge rows x 10 columns
    y[60:70, 40:46] = 1
    assert sorted(E.edge_cluster_sizes(y, RNG).tolist()) == [12, 20]
    assert E.edge_cluster_sizes(np.zeros((100, 60)), RNG).size == 0


def test_cells_beyond_rmax_and_behind_the_edge_do_not_count():
    y = np.zeros((100, 60), np.uint8)
    y[95:99, 5:9] = 1                                                  # beyond 50 m for r_max 40
    assert E.edge_cluster_sizes(y, RNG, r_max=40.0).size == 0
    y[10:20, 5:9] = 1                                                  # a deep block: only its first two rows per column are edge cells
    assert E.edge_cluster_sizes(y, RNG).tolist() == [8]


def test_summary_values():
    s = E.summarise([np.array([20]), np.array([12, 20]), np.zeros(0, int)])
    assert s["frames"] == 3 and abs(s["clusters_mean"] - 1.0) < 1e-12 and s["clusters_median"] == 1.0
    assert abs(s["largest_share_mean"] - (1.0 + 20 / 32) / 2) < 1e-12
