"""Known-answer tests for the edge-term ablation of addendum B28 (synthetic frames and LODO folders)."""
import numpy as np
import pytest

import addendum_boreas_cluster_ablation as CA
import addendum_boreas_edge_ablation as E
import g3_boreas as G
import registered_boreas as RB
import sa_cmr_core as C
from test_addendum_boreas_cluster_ablation import HELD, build, two_clusters
from test_registered_boreas import CFG


def weights(name):
    return C.compute_beta_safe_weights(two_clusters(), G.ROW_RANGE, **E.weights_of(name))


def test_centre_is_the_registered_weighting_and_mu0_has_no_edge_part():
    w, ok = weights("centre")
    ref, _ = C.compute_beta_safe_weights(two_clusters(), G.ROW_RANGE, **G.WEIGHTS)
    assert ok and np.array_equal(w, ref)
    w0, ok0 = weights("mu0")
    only_regular, _ = C.compute_beta_safe_weights(two_clusters(), G.ROW_RANGE, **dict(G.WEIGHTS, mu=0.0))
    assert ok0 and np.array_equal(w0, only_regular) and abs(w0.sum() - 1.0) < 1e-12
    assert w0[12:14, 10:13].sum() > 0.0                       # without the edge term the interior cells weigh too


def test_uniform_variant_weighs_every_occupied_cell_in_the_roi_equally():
    w, ok = weights("uniform")
    occ = two_clusters() > 0
    inside = occ & (G.ROW_RANGE <= G.WEIGHTS["r_max"])
    assert ok and abs(w.sum() - 1.0) < 1e-9
    assert np.allclose(w[inside], 1.0 / inside.sum()) and np.all(w[~inside] == 0.0)


def test_rows_of_the_centre_variant_equal_the_registered_drive_rule(tmp_path):
    lodo, new = build(tmp_path)
    rows = E.net_rows(HELD, 2026, lodo, new, CFG, 0.3, 1)
    reg = [r for r in RB.net_rows(HELD, 2026, lodo, new, CFG, [0.3], 1) if r["pool"] == "primary_25" and r["variant"] == "crc_drive"]
    assert [r["variant"] for r in rows] == ["centre", "mu0", "uniform"] and len(reg) == 1
    c = rows[0]
    assert abs(c["own_ratio"] - reg[0]["loss_ratio"]) < 1e-12 and abs(c["pfa"] - reg[0]["pfa"]) < 1e-12 and c["centre_ratio"] == c["own_ratio"]
    assert CA.check_identity(rows, [dict(r, alpha=str(r["alpha"]), seed=str(r["seed"])) for r in reg]) == 1
    for r in rows:                       # every ratio is a mean of per-frame losses in [0, 1] divided by alpha
        assert 0.0 <= r["own_ratio"] <= 1.0 / 0.3 and 0.0 <= r["uniform_ratio"] <= 1.0 / 0.3 and 0.0 <= r["pfa"] <= 1.0


def test_summary_reports_the_paired_pfa_difference(tmp_path):
    base = dict(held_out="h", seed=1, alpha=0.08, feasible=1, own_ratio=0.5, centre_ratio=0.5, uniform_ratio=0.4, deg_rate=0.0, n_units=24, n_frames=10, k=3)
    rows = [dict(base, variant="centre", mu=0.5, pfa=0.20), dict(base, variant="mu0", mu=0.0, pfa=0.23), dict(base, variant="uniform", mu=0.0, pfa=0.30)]
    s = {r["variant"]: r for r in E.summarise(rows)}
    assert s["mu0_minus_centre_pfa"]["pfa"] == pytest.approx(0.03) and s["centre"]["pfa"] == 0.20 and s["uniform"]["pfa"] == 0.30
