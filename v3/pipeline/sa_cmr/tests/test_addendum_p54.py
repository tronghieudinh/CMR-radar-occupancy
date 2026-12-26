"""Known-answer test of the P5.4 probabilities on a small hand-made example."""
import numpy as np

import addendum_p54 as A


def test_probabilities_at_a_threshold_index():
    k_h = np.array([2, 5, 9, 3]); k_k = np.array([4, 5, 12, 3]); k_kg = np.array([6, 5, 12, 8])
    coll = np.array([True, False, False, True])
    p = A.probabilities(5, k_h, k_k, k_kg, coll)
    # H = 1 where 5 >= k_h: frames 0, 1, 3; H_K where 5 >= k_k: frames 1, 3 (frame 0 has k_k = 4 -> 5 >= 4 yes) -> frames 0, 1, 3 as well
    assert p["pr_H"] == 0.75 and p["pr_H_K"] == 0.75 and p["pr_H_KT"] == 0.25 and p["pr_coll"] == 0.5
    assert p["coll_without_H_K"] == 0 and p["coll_without_H"] == 0
    bad = A.probabilities(3, k_h, k_k, k_kg, np.array([True, False, False, False]))              # a collision at frame 0 where k=3 < k_k=4
    assert bad["coll_without_H_K"] == 1 and bad["coll_without_H"] == 0
