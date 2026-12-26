"""Known-answer tests for sa_cmr_core.py (weights, loss curves, CRC, units, ACI, trigger, corridor)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "plan"))
import sa_cmr_core as C  # noqa: E402

VAL_LENGTHS = [11, 41, 290, 8, 228, 108, 179, 208, 5, 56, 31, 69, 75, 25, 1, 38, 110, 183]


def test_weights_single_cell_is_all_mass():
    gt = np.zeros((4, 3)); gt[1, 1] = 1
    rng = np.repeat(np.array([[1.0], [2.0], [3.0], [60.0]]), 3, axis=1)
    w, ok = C.compute_beta_safe_weights(gt, rng)
    assert ok and abs(w.sum() - 1) < 1e-12 and abs(w[1, 1] - 1) < 1e-12  # a lone cell has no valid cluster -> L_reg


def test_weights_two_cell_cluster_known_value():
    gt = np.zeros((4, 3)); gt[1, 1] = gt[2, 1] = 1
    r = np.array([1.0, 2.0, 3.0, 4.0]); rng = np.repeat(r[:, None], 3, axis=1)
    mu, beta, r0 = 0.5, 0.5, 25.0
    w, ok = C.compute_beta_safe_weights(gt, rng, r0=r0, mu=mu, beta=beta, c_min=2, k_edge=2)
    reg = np.exp(-r[[1, 2]] / r0); reg = reg / reg.sum()
    edge = np.exp(-r[[1, 2]] / r0) * 2.0 ** (-beta); edge = edge / edge.sum()  # same size for both cells
    expect = (1 - mu) * reg + mu * edge
    assert ok and np.allclose(w[[1, 2], 1], expect) and abs(w.sum() - 1) < 1e-12


def test_weights_empty_or_out_of_roi_invalid():
    rng = np.repeat(np.array([[1.0], [60.0]]), 2, axis=1)
    gt = np.zeros((2, 2)); gt[1, :] = 1  # occupied only beyond r_max
    w, ok = C.compute_beta_safe_weights(gt, rng)
    assert (not ok) and w.sum() == 0


def test_loss_curve_matches_brute_force_and_endpoints():
    rg = np.random.default_rng(0)
    s = rg.normal(size=(6, 5)); w = rg.random((6, 5)); w[w < 0.5] = 0; w /= w.sum()
    g = np.concatenate(([-np.inf], np.sort(rg.normal(size=20)), [np.inf]))
    got = C.frame_safe_loss_curve(s, w, g)
    brute = np.array([w[s < x].sum() for x in g])
    assert np.allclose(got, brute) and got[0] == 0 and abs(got[-1] - 1) < 1e-12 and np.all(np.diff(got) >= -1e-12)


def test_crc_select_known_values():
    L = np.array([[0, 0, 1.0], [0, 0.25, 1], [0, 0, 0], [0, 0, 0]]) ; L[1] = [0, 0.25, 1]; L[0] = [0, 0, 1]
    g = np.array([-np.inf, 0.0, 1.0])
    assert C.crc_select_threshold(L, g, 0.4) == 0.0       # (0.25+1)/5 = 0.25 ok ; (2+1)/5 = 0.6 not
    assert C.crc_select_threshold(L, g, 0.19) == -np.inf   # alpha < 1/(n+1)
    assert C.crc_select_threshold(L[:0], g, 0.5) == -np.inf


def test_leave_one_out_deterministic_bound():
    rg = np.random.default_rng(1)
    n1 = 30; K = 40; gam = np.concatenate(([-np.inf], np.linspace(0, 1, K - 1)))
    for _ in range(50):
        steps = rg.random((n1, K - 1)) < 0.1
        curves = np.concatenate([np.zeros((n1, 1)), np.minimum(1.0, np.cumsum(steps * rg.random((n1, K - 1)), axis=1))], axis=1)
        a = 0.1
        tot = 0.0
        for j in range(n1):
            gj = C.crc_select_threshold(np.delete(curves, j, axis=0), gam, a)
            tot += curves[j][list(gam).index(gj)] if np.isfinite(gj) else 0.0
        assert tot <= a * n1 + 1e-9


def test_joint_is_min_and_veh_filtered():
    gam = np.array([-np.inf, 0.0, 1.0, 2.0])
    safe = np.zeros((10, 4)); safe[:, 2:] = 0.01
    veh = np.zeros((10, 4)); veh[:, 3] = 1.0
    out = C.calibrate_dual_label_joint(safe, gam, 0.2, veh, np.array([True] * 6 + [False] * 4), gam, 0.3)
    assert out["gamma_joint"] == min(out["gamma_safe"], out["gamma_veh"]) and out["n_veh_units"] == 6


def test_gapped_subblocks_gap_and_counts():
    for g, expect in ((10, 53), (15, 46)):
        b = [x for x in C.build_gapped_subblocks(VAL_LENGTHS, 20, g, None) if x[2] - x[1] == 20]
        assert len(b) == expect and len(C.build_gapped_subblocks(VAL_LENGTHS, 20, g, None)) == expect   # no short blocks any more
        for r in range(len(VAL_LENGTHS)):
            rb = sorted(x for x in b if x[0] == r)
            assert all(rb[i + 1][1] - rb[i][2] >= g for i in range(len(rb) - 1))
            assert all(x[2] <= VAL_LENGTHS[r] for x in rb)


def _run_aci(scores, alpha, eta, delay, gam, clip=False):
    """Independent re-implementation (one occupied cell per frame, loss = 1{s < gamma})."""
    q = 0.0; buf = []; out = []
    for s in scores:
        g = -np.inf if q <= 0 else (np.inf if q >= 1 else gam[min(int(np.floor(q * len(gam))), len(gam) - 1)])
        loss = 1.0 if (np.isposinf(g) or (np.isfinite(g) and s < g)) else 0.0
        out.append((g, loss)); buf.append(loss)
        if len(buf) > delay:
            q += eta * (alpha - buf.pop(0))
            if clip:
                q = min(1.0, max(0.0, q))
    return out


def test_aci_core_matches_reference_and_bound():
    rg = np.random.default_rng(2)
    gam = np.linspace(-3, 3, 121)
    for delay in (0, 1, 10, 40):
        s = rg.normal(size=800) - np.where(np.arange(800) > 400, 1.5, 0)  # shift in the middle
        ref = _run_aci(s, 0.08, 0.02, delay, gam)
        aci = C.UnclippedDelayedCounterfactualACI(gam, 0.08, 0.02, -np.inf, delay=delay)
        got = [aci.step(np.array([x]), np.array([1.0]), True, True)["gamma_safe"] for x in s]
        assert np.array_equal(np.array(got), np.array([g for g, _ in ref]))
        avg = np.mean([l for _, l in ref]); N = len(s)
        assert avg <= 0.08 + 1 / (0.02 * N) + (delay + 1) * 0.92 / N + 1e-12


def test_clip_counterexample_and_unclipped_recovery():
    gam = np.linspace(-3, 3, 121); s = np.full(2000, -10.0)   # every finite threshold misses
    clipped = np.mean([l for _, l in _run_aci(s, 0.02, 0.05, 0, gam, clip=True)])
    unclipped = np.mean([l for _, l in _run_aci(s, 0.02, 0.05, 0, gam, clip=False)])
    assert abs(clipped - 0.5) < 0.01
    assert unclipped <= 0.02 + 1 / (0.05 * 2000) + 0.98 / 2000 and unclipped >= 0.02 - (1 + 0.05 * 0.02) / (0.05 * 2000)


def test_shift_trigger_hysteresis():
    rg = np.random.default_rng(3)
    feats = rg.normal(size=(500, 3))
    t = C.UnsupervisedShiftTrigger.fit(feats, delta_trig=0.05, k_hold=5)
    assert t.update(feats.mean(0))[0] is False
    active = [t.update(np.array([20.0, 20.0, 20.0]))[0]]
    seq = [t.update(feats.mean(0))[0] for _ in range(7)]
    assert active[0] and seq[:4] == [True] * 4 and seq[-1] is False


def test_corridor_basic_cases():
    sc = np.zeros((5, 5)); occ = np.zeros((5, 5)); occ[2, 2] = 1
    K = np.ones((5, 5), bool); S = np.zeros((5, 5), bool); S[0, :] = True
    G = np.zeros((5, 5), bool); G[4, :] = True
    sc[2, 2] = 0.2   # occupied cell with low score
    assert C.corridor_reachability_loss(sc, occ, K, S, G, 0.1)[0] == 0   # masked at gamma 0.1? score .2 >= .1 -> masked, no miss
    assert C.corridor_reachability_loss(sc, occ, K, S, G, 0.5) == (1, 1)  # unmasked occupied cell reachable and leads to goal
    assert C.corridor_reachability_loss(sc, occ, K, S, G, -np.inf) == (0, 0)


def test_warm_start_keeps_every_grid_point():
    gam = np.linspace(-3, 3, 121)
    for pos in (0, 1, 60, 119, 120):                    # lowest and highest finite points included
        q = C._warm_start_q(gam[pos], gam)
        assert 0 < q < 1 and C._gamma_from_q(q, gam) == gam[pos]
    assert C._warm_start_q(-np.inf, gam) == 0.0 and C._warm_start_q(np.inf, gam) == 1.0
    assert C._gamma_from_q(0.0, gam) == -np.inf and C._gamma_from_q(1.0, gam) == np.inf
    try:
        C._warm_start_q(0.0, np.array([]))
        assert False
    except ValueError:
        pass


def test_short_recordings_are_skipped():
    assert C.build_gapped_subblocks([5, 19, 20], 20, 15, None) == [(2, 0, 20)]


def test_trigger_cross_fit_is_closer_to_nominal_false_alarm_rate():
    rg = np.random.default_rng(0)
    err_in, err_cf = [], []
    for k in range(60):
        F = rg.normal(size=(120, 5)); fresh = rg.normal(size=(4000, 5))
        for cf, store in ((False, err_in), (True, err_cf)):
            t = C.UnsupervisedShiftTrigger.fit(F, delta_trig=0.05, k_hold=1, cross_fit=cf)
            d = np.sqrt(np.einsum("ij,jk,ik->i", fresh - t.mean_vec, t.inv_cov, fresh - t.mean_vec))
            store.append((d > t.tau_d).mean() - 0.05)
    assert abs(np.mean(err_cf)) < abs(np.mean(err_in))          # in-sample threshold is biased low (too many alarms)
    assert np.mean(err_in) > 0.01


def test_corridor_no_obstacle_and_corner_cutting_and_lattice1():
    sc = np.zeros((5, 5)); occ = np.zeros((5, 5)); K = np.ones((5, 5), bool)
    S = np.zeros((5, 5), bool); S[0, 2] = True; Gm = np.zeros((5, 5), bool); Gm[4, :] = True
    assert C.corridor_reachability_loss(sc, occ, K, S, Gm, 1.0) == (0, 0)          # no obstacle: loss 0
    # two masked cells touching at a corner block an orthogonal route but allow a diagonal squeeze
    sc2 = np.zeros((4, 4)); sc2[1, 1] = 5.0; sc2[2, 0] = 5.0; sc2[1, 0] = 5.0; sc2[2, 1] = 5.0   # masked block rows 1-2, cols 0-1
    occ2 = np.zeros((4, 4)); occ2[3, 3] = 1; sc2[3, 3] = 0.0
    K2 = np.ones((4, 4), bool); S2 = np.zeros((4, 4), bool); S2[0, 0] = True; G2 = np.zeros((4, 4), bool); G2[3, :] = True
    assert C.corridor_reachability_loss(sc2, occ2, K2, S2, G2, 1.0)[0] == 1
    sc3 = np.zeros((3, 3)); sc3[0, 1] = 5.0; sc3[1, 0] = 5.0                        # S at (0,0): only the diagonal step to (1,1) is open
    occ3 = np.zeros((3, 3)); occ3[1, 1] = 1; sc3[1, 1] = 0.0
    K3 = np.ones((3, 3), bool); S3 = np.zeros((3, 3), bool); S3[0, 0] = True; G3 = np.zeros((3, 3), bool); G3[2, :] = True
    assert C.corridor_reachability_loss(sc3, occ3, K3, S3, G3, 1.0)[0] == 1
    assert C.corridor_reachability_loss(sc3, occ3, K3, S3, G3, 1.0, no_corner_cutting=True)[0] == 0
    assert C.corridor_reachability_loss(sc, occ, K, S, Gm, 1.0, planner_type="lattice1") == (0, 0)


def test_exact_permutation_small_n():
    r = C.paired_unit_permutation_test(np.ones(10) * 2.0, np.zeros(10))
    assert abs(r["p_value"] - 2 / 1024) < 1e-12            # only all-plus and all-minus reach the observed mean
    r0 = C.paired_unit_permutation_test(np.arange(8.0), np.arange(8.0))
    assert r0["p_value"] == 1.0
