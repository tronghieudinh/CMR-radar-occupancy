"""Known-answer tests for the short-horizon and gate-coverage analysis of addendum B29."""
import numpy as np
import pytest

import addendum_online_short_horizon as A
import g3_boreas as G
from tests.test_g3 import one_cell_curves


def test_prefix_rows_use_the_clean_frames_of_the_first_w_frames_and_the_bound_of_the_proposition():
    loss = np.zeros(200); loss[:60] = 1.0                   # the first 60 frames lose everything
    clean = np.ones(200, bool); clean[30:40] = False        # ten frames are excluded by the gate
    rows = {r["window"]: r for r in A.prefix_rows(loss, clean, 0.08, windows=(50, 120, 1000))}
    assert set(rows) == {50, 120}                           # a window longer than the stream is skipped
    assert rows[50]["n_clean"] == 40 and rows[50]["ratio"] == pytest.approx(1.0 / 0.08)
    assert rows[120]["n_clean"] == 110 and rows[120]["ratio"] == pytest.approx((50 / 110) / 0.08)
    n = 40
    assert rows[50]["bound_ratio"] == pytest.approx((0.08 + 1 / (0.02 * n) + 41 * 0.92 / n) / 0.08)
    assert rows[50]["within_bound"] == 1                    # 1 <= 0.08 + 1.25 + ... : the bound is large at a short horizon


def test_rolling_rows_distribution_over_windows():
    loss = np.array([1, 1, 0, 0, 0, 0, 1, 1], float)
    clean = np.ones(8, bool)
    (r,) = A.rolling_rows(loss, clean, 0.5, windows=(4,))
    means = np.array([2, 1, 0, 0, 1]) / 4 / 0.5             # windows 0-3, 1-4, 2-5, 3-6, 4-7
    assert r["n_windows"] == 5 and r["max"] == pytest.approx(means.max()) and r["q50"] == pytest.approx(np.quantile(means, 0.5))
    assert r["frac_above_1"] == pytest.approx(0.0)          # ratios are 1.0, 0.5, 0, 0, 1.0 (none strictly above 1)
    only_closed = A.rolling_rows(loss, np.zeros(8, bool), 0.5, windows=(4,))
    assert only_closed == []                                 # windows with no clean frame are not reported


def test_gate_rows_split_open_and_closed_frames():
    loss = np.array([0.0, 1.0, 1.0, 0.0]); fa = np.array([0.1, 0.2, 0.3, 0.4])
    valid = np.array([True, True, True, False]); ok = np.array([True, False, False, True])
    g = A.gate_rows(loss, fa, valid, ok)
    assert g["open_share"] == 0.5 and g["longest_closed_run"] == 2 and g["valid_share"] == 0.75
    assert g["loss_open"] == 0.0 and g["loss_closed"] == 1.0 and g["n_valid_open"] == 1 and g["n_valid_closed"] == 2
    assert g["pfa_open"] == pytest.approx(0.25) and g["pfa_closed"] == pytest.approx(0.25)


def toy():
    N = 120
    L = one_cell_curves(np.full(N, -30.0))
    base = dict(loss=L, fa=np.zeros_like(L), feats=np.zeros((N, 4)), valid=np.ones(N, bool))
    cal = dict(base, ratio=np.full(N, 0.3))
    stream = dict(base, ratio=np.where(np.arange(N) % 4 == 0, 0.9, 0.3))
    return cal, stream


def test_sequences_reproduce_the_registered_policies_and_identity_check():
    cal, stream = toy()
    ref = {r["method"]: r for r in G.run_methods(cal, stream, 0.3, delays=(40,), rho_grid=(1.5,))}
    seqs, ok = A.sequences(cal, stream, alpha=0.3)
    clean = stream["valid"] & ok
    t = np.arange(len(ok))
    for name in A.POLICIES:
        mine = float(stream["loss"][t, seqs[name]][clean].mean() / 0.3)
        assert mine == pytest.approx(ref[name]["ratio_clean"], abs=1e-12)
    pre, rol, gat, ident = A.stream_rows(cal, stream, "d", "rain", 2026, alpha=0.3)
    registered = [dict(drive="d", seed="2026", pool="clear_15", alpha="0.3", method=r["method"], ratio_clean=str(r["ratio_clean"])) for r in ref.values()]
    assert A.check_identity(ident, registered, alpha=0.3) == 2
    bad = [dict(r, ratio_clean=str(float(r["ratio_clean"]) + 1e-6)) for r in registered]
    with pytest.raises(SystemExit):
        A.check_identity(ident, bad, alpha=0.3)
