"""Known-answer tests for the grid-resolution analysis of addendum B39a (synthetic logits)."""
import numpy as np
import pytest

import addendum_radial_grid_resolution as G


def test_rank_score_is_invariant_to_strictly_increasing_maps():
    rg = np.random.default_rng(0)
    s = rg.normal(size=5000) * 3
    h = lambda x: np.tanh(x / 10.0)
    u0 = G.rank_score_fn(np.sort(s), lambda x: x)(s)
    u1 = G.rank_score_fn(np.sort(h(s)), h)(s)
    assert np.array_equal(u0, u1)


def test_rank_score_range_and_order():
    s = np.arange(100.0)
    u = G.rank_score_fn(np.sort(s), lambda x: x)(s)
    assert u.min() == pytest.approx(-20 + 40 / 100) and u.max() == pytest.approx(20.0) and np.all(np.diff(u) > 0)


def test_identity_check_stops_on_a_changed_row():
    reg = [dict(run="a", variant="V3a", tier="record", split="0", alpha="0.08", alpha_veh="", own_loss="0.02", pfa_roi="0.3")]
    ok = [dict(run="a", alpha=0.08, loss="V3a", own_loss=0.02, pfa_roi=0.3)]
    assert G.check_identity(ok, reg) == 1
    with pytest.raises(SystemExit):
        G.check_identity([dict(ok[0], pfa_roi=0.31)], reg)


def test_summary_shift_statistics():
    base = dict(run="a", map="x^3", loss="V3a", k=3, own_ratio=0.3, pfa=0.2, cells_differ=0, cells=100, share_differ=0.0,
                own_ratio_rel_change=0.0, pfa_rel_change=0.0)
    rows = [dict(base, variant="F", threshold_shift_steps=0.5, cells_differ=4, share_differ=0.04), dict(base, run="b", variant="F", threshold_shift_steps=2.0),
            dict(base, variant="R", threshold_shift_steps=float("nan"))]
    s = [x for x in G.summarise(rows) if x["variant"] == "F" and x["loss"] == "V3a"][0]
    assert s["max_cells_differ"] == 4 and s["share_shift_le_1_step"] == 0.5 and s["max_shift_steps"] == 2.0
