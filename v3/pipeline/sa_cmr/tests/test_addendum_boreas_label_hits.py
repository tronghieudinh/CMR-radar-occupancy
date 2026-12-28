"""Known-answer test of addendum_boreas_label_hits: hand-counted cells on a 4 x 2 grid."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import addendum_boreas_label_hits as H  # noqa: E402


class LabelHits(unittest.TestCase):
    def test_counts(self):
        # column 0: free, hit, shadow, shadow.  column 1: free, free, free, shadow (beyond lidar coverage).
        label = np.array([[0, 0], [1, 0], [1, 0], [1, 1]], np.uint8)
        observed = np.array([[1, 1], [1, 1], [0, 1], [0, 0]], bool)
        c = H.frame_counts(label, observed, r_max=4.0, r0=1.0, k_edge=2)
        self.assertEqual((c["occ"], c["occ_hit"], c["edge"], c["edge_hit"]), (4, 1, 3, 1))
        w = np.exp(-np.array([0.5, 1.5, 2.5, 3.5]))
        self.assertAlmostEqual(c["occ_w"], w[1] + w[2] + 2 * w[3])
        self.assertAlmostEqual(c["occ_hit_w"], w[1])
        s = H.shares(c)
        self.assertAlmostEqual(s["occ_hit"], 0.25)
        self.assertAlmostEqual(s["edge_hit"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
