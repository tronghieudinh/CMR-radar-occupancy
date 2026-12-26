"""Known-answer tests for g3_boreas.py on synthetic one-cell frames."""
import os
import sys

import numpy as np

import g3_boreas as G
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "plan"))
from tests.test_sa_cmr_core import _run_aci  # noqa: E402


def one_cell_curves(scores):
    """Loss curve of a frame with a single occupied cell: 1{s < gamma} on the extended grid (+inf column = 1)."""
    L = np.zeros((len(scores), G.KF + 2))
    for t, s in enumerate(scores):
        L[t, :G.KF + 1] = (s < G.GRID).astype(float)
        L[t, 0] = 0.0
        L[t, G.INF_COL] = 1.0
    return L


def test_aci_curves_match_reference_and_bound():
    rg = np.random.default_rng(0)
    s = rg.normal(size=600) - np.where(np.arange(600) > 300, 1.5, 0)
    L = one_cell_curves(s)
    valid = np.ones(600, bool)
    for d in (0, 1, 10):
        k = G.aci_curves(L, valid, valid, 0.08, 0.02, d, 0, clip=False)
        ref = _run_aci(s, 0.08, 0.02, d, G.GRID[1:], clip=False)
        got = L[np.arange(600), k]
        assert np.allclose(got, [l for _, l in ref])
        assert got.mean() <= 0.08 + 1 / (0.02 * 600) + (d + 1) * 0.92 / 600


def test_clip_counterexample_on_curves():
    s = np.full(1000, -30.0)        # below every finite grid point: every finite threshold misses
    L = one_cell_curves(s); v = np.ones(1000, bool)
    unc = L[np.arange(1000), G.aci_curves(L, v, v, 0.02, 0.05, 0, 0, clip=False)].mean()
    clp = L[np.arange(1000), G.aci_curves(L, v, v, 0.02, 0.05, 0, 0, clip=True)].mean()
    assert abs(clp - 0.5) < 0.02 and unc < 0.05


def test_invalid_frames_give_no_feedback():
    s = np.full(200, -30.0); L = one_cell_curves(s)
    v = np.zeros(200, bool)
    k = G.aci_curves(L, v, np.ones(200, bool), 0.02, 0.05, 0, 0)
    assert np.all(k == 0)           # q never moves: stays at -inf


def test_idx_of_gamma():
    assert G.idx_of_gamma(-np.inf) == 0 and G.idx_of_gamma(np.inf) == G.INF_COL
    assert G.GRID[G.idx_of_gamma(G.GRID[57])] == G.GRID[57]


def test_prep_and_methods_on_small_run(tmp_path):
    rg = np.random.default_rng(1)
    N = 160
    lab = np.zeros((N, G.ROWS, G.COLS), np.uint8)
    for i in range(N):
        r = int(rg.integers(10, 100)); c = int(rg.integers(20, 200)); lab[i, r:r + 3, c:c + 5] = 1
    lg = (2.0 * lab + rg.normal(size=lab.shape)).astype(np.float32)
    d = tmp_path / "run"; d.mkdir()
    np.save(d / "val_logits.npy", lg); np.save(d / "val_labels.npy", lab)
    open(d / "frame_ids_val.txt", "w").write("\n".join(f"boreas-2021-01-01-00-00-{i // 40:03d}_{1000000 * i}" for i in range(N)))
    a = G.prep_stream(str(d), "val", jobs=1); b = G.prep_stream(str(d), "val", jobs=3)
    assert np.allclose(a["loss"], b["loss"]) and np.array_equal(a["valid"], b["valid"])      # parallel == serial
    assert np.all(a["loss"][:, 0] == 0) and a["valid"].all() and np.all(a["fa"][:, 0] == 1) and np.all(a["fa"][:, G.INF_COL] == 0)
    rows = G.run_methods(a, a, 0.3, delays=(0, 2), rho_grid=(1.5, 2.5))
    names = {r["method"] for r in rows}
    assert {"static", "always_fb_rho1.5", "always_fb_rho2.5", "trigger_entropy_rho2.5", "trigger_Dt_rho1.5", "oracle", "aci_unclipped_d0", "aci_clipped_d2"} <= names
    by = {r["method"]: r for r in rows}
    assert by["always_fb_rho2.5"]["pfa"] >= by["static"]["pfa"] - 1e-12 and by["always_fb_rho2.5"]["loss_valid"] <= by["static"]["loss_valid"] + 1e-12
    assert by["always_fb_rho2.5"]["pfa"] >= by["always_fb_rho1.5"]["pfa"] - 1e-12      # larger rho: more conservative
    assert all("deg_rate" in r and "max_deg_run" in r for r in rows)
    assert all(r["within_bound"] == 1 for r in rows if r["method"].startswith("aci_unclipped"))


def test_longest_run_and_degradation_columns():
    assert G.longest_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)) == 3 and G.longest_run(np.zeros(4, bool)) == 0
    s = np.full(300, -30.0); L = one_cell_curves(s); v = np.ones(300, bool)
    k = G.aci_curves(L, v, v, 0.02, 0.05, 0, 0)
    assert (k == 0).mean() > 0.9 and G.longest_run(k == 0) >= 40       # hard frames freeze the mask at -inf for tens of frames


def test_set_grid_and_tn6_settings():
    import g3_boreas as G3
    try:
        G3.set_grid(100)
        assert len(G3.GRID) == 101 and G3.KF == 100 and G3.INF_COL == 101 and np.isneginf(G3.GRID[0]) and G3.GRID[-1] == 20.0
        assert G3.idx_of_gamma(-np.inf) == 0 and G3.idx_of_gamma(np.inf) == 101 and G3.idx_of_gamma(G3.GRID[7]) == 7
    finally:
        G3.set_grid(G3.GRID_SIZE_DEFAULT)
    assert len(G3.GRID) == 401
    sets = G3.tn6_settings()
    assert sets[0][0] == "centre" and len(sets) == 9
    for name, prm in sets[1:]:
        assert sum(prm[k] != G3.TN6_CENTRE[k] for k in prm) == 1, name
