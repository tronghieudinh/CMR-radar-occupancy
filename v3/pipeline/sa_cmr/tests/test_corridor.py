"""Known-answer and property tests for corridor_tn5.py (Theorem 4 inclusion, dominance, bisection)."""
import numpy as np

import corridor_tn5 as T
import sa_cmr_core as C


def scene(rg, n=10):
    sc = rg.random((n, n)); occ = (rg.random((n, n)) < 0.12).astype(np.uint8)
    K = np.zeros((n, n), bool); K[:, 2:8] = True
    S = np.zeros((n, n), bool); S[0, 2:8] = True
    G = np.zeros((n, n), bool); G[n - 1, 2:8] = True
    return sc, occ, K, S, G


def test_bisection_equals_bruteforce():
    rg = np.random.default_rng(0)
    grid = np.concatenate(([-np.inf], np.linspace(0, 1, 41)))
    for pl in ("astar", "lattice"):
        for _ in range(40):
            sc, occ, K, S, G = scene(rg)
            for w in (0, 1):
                assert T.crossing_index(sc, occ, K, S, G, grid, w, planner=pl) == T.crossing_index_bruteforce(sc, occ, K, S, G, grid, w, planner=pl)


def test_dominance_and_monotone():
    rg = np.random.default_rng(1)
    grid = np.concatenate(([-np.inf], np.linspace(0, 1, 41)))
    for _ in range(40):
        sc, occ, K, S, G = scene(rg)
        k = T.crossing_index(sc, occ, K, S, G, grid, 0); kg = T.crossing_index(sc, occ, K, S, G, grid, 1)
        assert kg >= k            # H_KG <= H_K pointwise: it can only cross later
        losses = [C.corridor_reachability_loss(sc, occ, K, S, G, g)[0] for g in grid]
        assert all(a <= b for a, b in zip(losses, losses[1:]))


def test_collision_implies_loss_one():
    """Theorem 4 part 1: any K-confined, mask-respecting path that touches an occupied cell forces H_K = 1."""
    rg = np.random.default_rng(2)
    seen = 0
    for pl in ("astar", "lattice"):
        for _ in range(300):
            sc, occ, K, S, G = scene(rg)
            g = rg.random()
            path = T.plan_path(sc, K, S, G, g, pl)
            if path is None:
                continue
            assert all(K[r, c] and sc[r, c] < g for r, c in path)       # confined and mask-respecting
            if T.collides(path, occ):
                seen += 1
                hk, hkg = C.corridor_reachability_loss(sc, occ, K, S, G, g, planner_type=pl)
                assert hk == 1 and hkg == 1                              # found the goal and collided
    assert seen > 20


def test_tiny_planner_cases():
    sc = np.zeros((4, 3)); K = np.ones((4, 3), bool)
    S = np.zeros((4, 3), bool); S[0, 1] = True
    G = np.zeros((4, 3), bool); G[3, :] = True
    assert T.plan_path(sc, K, S, G, 1.0) is not None and T.plan_path(sc, K, S, G, -np.inf) is None
    sc2 = sc.copy(); sc2[1, :] = 5.0   # a full masked row blocks every path
    assert T.plan_path(sc2, K, S, G, 1.0) is None
