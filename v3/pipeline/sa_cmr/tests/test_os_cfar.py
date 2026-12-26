"""Known-answer tests for the logit-domain OS-CFAR baseline."""
import numpy as np

import baseline_os_cfar as O
import baselines_g1_g2 as B
import tn1_tn2_radial_val as T
from tests.test_tn1_tn2 import make_run


def brute_background(s, r, a, guard, ref, p):
    vals = []
    for i in range(max(0, r - ref[0]), min(s.shape[0], r + ref[0] + 1)):
        for j in range(max(0, a - ref[1]), min(s.shape[1], a + ref[1] + 1)):
            if abs(i - r) <= guard[0] and abs(j - a) <= guard[1]:
                continue
            vals.append(s[i, j])
    vals.sort()
    k = max(int(np.ceil(p * len(vals))) - 1, 0)
    return vals[k]


def test_background_matches_brute_force_including_edges():
    s = np.random.default_rng(1).normal(size=(20, 17))
    q = O.os_cfar_background(s)
    for r, a in [(0, 0), (0, 8), (19, 16), (10, 8), (3, 14), (19, 2)]:
        assert q[r, a] == brute_background(s, r, a, O.GUARD, O.REF, O.QUANTILE)


def test_constant_map_gives_zero_and_isolated_target_is_kept():
    assert np.all(O.os_cfar_scores(np.full((30, 30), 2.5)) == 0.0)
    s = np.zeros((40, 40)); s[20, 20] = 9.0
    z = O.os_cfar_scores(s)
    assert z[20, 20] == 9.0                       # the cell itself is excluded from its own reference
    assert z[20, 23] == 0.0 and z[20, 24] == 0.0  # a neighbour outside the guard sees the target but the 0.75 quantile ignores one outlier


def test_wide_object_is_masked_by_the_local_background():
    s = np.zeros((60, 60)); s[10:50, 10:50] = 5.0          # object much wider than the reference window
    z = O.os_cfar_scores(s)
    assert z[30, 30] == 0.0                                 # inside a wide object the normalised score vanishes (target masking)
    assert z[9, 30] == -5.0                                 # next to the object 68 of 144 reference cells are 0 and 76 are 5: the 0.75 quantile is 5


def test_quantile_commutes_with_monotone_maps_but_normalised_score_does_not():
    s = np.random.default_rng(2).normal(size=(25, 25))
    h = lambda x: np.exp(x)
    assert np.allclose(O.os_cfar_background(h(s)), h(O.os_cfar_background(s)))
    assert not np.allclose(O.os_cfar_scores(h(s)), h(O.os_cfar_scores(s)))


def test_rows_use_same_splits_and_report_feasibility(tmp_path):
    run, lab = make_run(tmp_path)
    veh = T.read_vehicles(lab)
    P = T.prep_run(run, veh, score_fn=O.os_cfar_scores)
    rows = O.os_cfar_rows(P, "r", 3, {"record": [0.3], "sub15": [0.3]}, seed=5, n_cal=4)
    base = B.baseline_rows(T.prep_run(run, veh), "r", 3, {"record": [0.3], "sub15": [0.3]}, seed=5, n_cal=4)
    a = [(r["split"], r["tier"], r["n_units"]) for r in rows]
    b = [(r["split"], r["tier"], r["n_units"]) for r in base if r["variant"] == "plugin"]
    assert a == b and rows and all(r["variant"] == "os_cfar_logit" for r in rows)
    assert all(0.0 <= r["pfa_roi"] <= 1.0 for r in rows if r["feasible"])


def test_variant_name_marks_sweep_configurations():
    assert O.variant_name(O.GUARD, O.REF, O.QUANTILE) == "os_cfar_logit"
    assert O.variant_name((2, 2), (4, 4), 0.5) == "os_cfar_logit_g2_r4_q0.5"
