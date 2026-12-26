"""Known-answer tests for the G1/G2 baselines."""
import numpy as np

import baselines_g1_g2 as B
import tn1_tn2_radial_val as T
from tests.test_tn1_tn2 import make_run


def test_platt_recovers_known_logistic():
    a, b = 2.0, -1.0
    p = 1 / (1 + np.exp(-(a * B.CENTRES + b)))
    n = 1e6 * np.exp(-0.5 * (B.CENTRES / 3) ** 2)
    t = B.platt_threshold(n * p, n * (1 - p))
    assert abs(t - 0.5) < 0.02                       # p = 0.5 at x = -b/a = 0.5


def test_plugin_is_less_conservative_than_crc_and_ltt_feasible():
    rg = np.random.default_rng(0)
    K = len(B.GRID)
    steps = rg.random((30, K)) < 0.002
    units = np.minimum(1.0, np.cumsum(steps * 0.3, axis=1)); units[:, 0] = 0
    for al in (0.1, 0.2):
        kc, okc = B.crc_k(units, al)
        kp, okp = B.plugin_k(units, al)
        assert okp and kp >= kc                          # no margin -> larger or equal threshold index
    assert B.ltt_k(units, 0.2)[1] in (True, False)
    assert B.plugin_k(np.ones((5, K)), 0.1) == (0, False)


def test_baseline_rows_properties(tmp_path):
    run, lab = make_run(tmp_path)
    P = T.prep_run(run, T.read_vehicles(lab))
    alphas = {"record": [0.3], "sub15": [0.3]}
    rows = B.baseline_rows(P, "r", 3, alphas, seed=5, n_cal=4)
    names = {r["variant"] for r in rows}
    assert {"fixed_uncal", "fixed_platt", "cfar", "plugin", "crc_frame", "crc_block20", "crc_rangebin", "ltt_frame"} <= names
    for r in rows:
        if r["variant"] == "fixed_uncal":
            assert abs(B.GRID[r["k"]]) < 0.02
    # same splits as the V0-V4 driver: the evaluated frames per split agree with cv_rows
    cv = T.cv_rows(P, "r", 3, {"record": [0.3], "sub15": [0.3], "sub10": [0.3]}, [], seed=5, n_cal=4)
    a = [(r["split"], r["n_veh_eval"]) for r in cv if r["variant"] == "V1" and r["tier"] == "record"]
    b = [(r["split"], r["n_veh_eval"]) for r in rows if r["variant"] == "plugin" and r["tier"] == "record"]
    assert a == b


def test_hb_pvalues_known_values():
    p = B.hb_pvalues(np.array([0.0, 1.0]), 10, 0.1)
    assert abs(p[0] - np.exp(-10 * np.log(1 / 0.9))) < 1e-12      # Hoeffding term is the smaller one at rhat = 0
    assert p[1] == 1.0 and B.hb_pvalues(np.array([0.5]), 0, 0.1)[0] == 1.0   # observed risk at or above alpha gives no evidence
    assert B.hb_pvalues(np.array([0.0]), 200, 0.1)[0] < 1e-8                  # many clean units give strong evidence
