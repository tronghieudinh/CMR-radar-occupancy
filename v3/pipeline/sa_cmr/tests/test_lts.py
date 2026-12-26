"""Known-answer tests for the temperature baselines (the network tests need torch and are skipped without it)."""
import numpy as np
import pytest

import baseline_lts as L
import baseline_os_cfar as O
import tn1_tn2_radial_val as T
from tests.test_tn1_tn2 import make_run


def test_range_temperature_recovers_known_temperatures():
    rg = np.random.default_rng(0)
    n = 200000
    rng_m = np.where(np.arange(n) % 2 == 0, 8.0, 30.0)               # half near, half mid
    z = rg.normal(0, 3.0, n)
    t_true = np.where(rng_m <= 15, 1.0, 2.5)
    y = (rg.random(n) < 1 / (1 + np.exp(-z / t_true))).astype(np.uint8)
    temps = L.fit_range_temperature(z, y, rng_m)
    assert abs(temps[0][2] - 1.0) < 0.1 and abs(temps[1][2] - 2.5) < 0.2


def test_global_temperature_does_not_change_the_mask_but_range_temperature_does():
    z = np.random.default_rng(1).normal(size=(256, 224))
    same = L.apply_range_temperature(z, [(0.0, 1e9, 2.0)], T.RANGE_M)
    assert np.array_equal(z >= 0.4, same >= 0.2)                       # monotone map z / 2: same mask at the matching threshold
    diff = L.apply_range_temperature(z, [(0.0, 15.0, 1.0), (15.0, 1e9, 3.0)], T.RANGE_M)
    assert not np.array_equal(z >= 0.4, diff >= 0.4)                   # per-band temperatures change the ordering across bands


def test_lts_learns_a_regional_temperature():
    pytest.importorskip("torch")
    rg = np.random.default_rng(2)
    n, H, W = 24, 32, 32
    z = rg.normal(0, 3.0, (n, H, W)).astype(np.float32)
    t_true = np.ones((H, W)); t_true[H // 2:, :] = 3.0          # the temperature depends on the range (row), as the network input allows
    y = (rg.random(z.shape) < 1 / (1 + np.exp(-z / t_true))).astype(np.uint8)
    net = L.fit_lts(z, y, np.ones(H, bool), epochs=40, batch=8, lr=1e-2, seed=0)
    import torch
    with torch.no_grad():
        t = net.temperature(torch.as_tensor(z[:4, None])).numpy()[:, 0]
    near, far = t[:, :H // 2 - 3].mean(), t[:, H // 2 + 3:].mean()
    assert far > 1.5 * near and 0.6 < near < 1.6                       # the far half is learned hotter than the near half


def test_lts_scores_keep_the_sign_of_the_logit():
    pytest.importorskip("torch")
    net = L.make_lts_net()
    s = np.random.default_rng(3).normal(size=(16, 16)) * 4
    out = L.lts_scores(net, s)
    assert np.array_equal(np.sign(out), np.sign(s.astype(np.float32).astype(np.float64)))


def test_splits_match_the_other_drivers(tmp_path):
    run, lab = make_run(tmp_path)
    P = T.prep_run(run, T.read_vehicles(lab))
    sp = L.split_indices(P, 3, seed=5, n_cal=4)
    rows = O.os_cfar_rows(T.prep_run(run, T.read_vehicles(lab), score_fn=O.os_cfar_scores), "r", 3, {"record": [0.3], "sub15": [0.3]}, seed=5, n_cal=4)
    a = [(r["split"], r["tier"], r["n_units"]) for r in rows]
    b = []
    for i, (cal, ev) in enumerate(sp):
        sl_cal = [P["slices"][r] for r in cal]
        for tier in ("record", "sub15"):
            b.append((i, tier, len(T.make_units(sl_cal, tier))))
    assert a == b
