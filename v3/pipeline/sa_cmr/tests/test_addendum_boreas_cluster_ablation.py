"""Known-answer tests for the cluster-weight ablation of addendum B15 (synthetic frames and LODO folders)."""
import os

import numpy as np
import pytest

import addendum_boreas_cluster_ablation as A
import g3_boreas as G
import registered_boreas as RB
import sa_cmr_core as C
from test_registered_boreas import CFG, write_part

HELD, OTHER = "boreas-2021-04-08-12-44", "boreas-2021-05-06-13-19"


def two_clusters():
    """Occupied blocks with 6 (cluster A) and 20 (cluster B) front cells at the same range; rows 10 to 13 are occupied."""
    y = np.zeros((G.ROWS, G.COLS), np.uint8)
    y[10:14, 10:13] = 1       # A: 3 columns, front cells = first 2 rows -> 6 cells
    y[10:14, 50:60] = 1       # B: 10 columns -> 20 front cells
    return y


def edge_share(name):
    """Share of the pure edge term (mu = 1) that falls on cluster A for the weights of variant `name`."""
    w, ok = C.compute_beta_safe_weights(two_clusters(), G.ROW_RANGE, **dict(A.weights_of(name), mu=1.0))
    assert ok and abs(w.sum() - 1.0) < 1e-12
    return float(w[10:12, 10:13].sum()), float(w[10:12, 50:60].sum())


def test_kappa_changes_the_split_between_clusters():
    a0, b0 = edge_share("kappa0")
    assert abs(a0 - 6 / 26) < 1e-12 and abs(b0 - 20 / 26) < 1e-12          # kappa 0: every front cell weighs the same
    a1, b1 = edge_share("kappa1")
    assert abs(a1 - 0.5) < 1e-12 and abs(b1 - 0.5) < 1e-12                  # kappa 1: every cluster weighs the same
    a5, b5 = edge_share("centre")
    assert a5 + b5 == pytest.approx(1.0)
    assert 6 / 26 < a5 < 0.5                                                 # kappa 0.5 lies between the two


def test_c_min_drops_small_clusters_and_falls_back_to_the_regular_term():
    w4, _ = C.compute_beta_safe_weights(two_clusters(), G.ROW_RANGE, **dict(A.weights_of("cmin4"), mu=1.0))
    assert w4[10:12, 10:13].sum() > 0.0                                      # 6 cells >= 4: kept
    w, ok = C.compute_beta_safe_weights(two_clusters(), G.ROW_RANGE, **dict(G.WEIGHTS, beta=0.5, c_min=7, mu=1.0))
    assert ok and w[10:12, 10:13].sum() == 0.0 and abs(w[10:12, 50:60].sum() - 1.0) < 1e-12   # A (6 cells) dropped, B carries all
    w, ok = C.compute_beta_safe_weights(two_clusters(), G.ROW_RANGE, **dict(G.WEIGHTS, beta=0.5, c_min=21, mu=1.0))
    assert ok and abs(w.sum() - 1.0) < 1e-12 and w[12:14, 10:13].sum() > 0.0  # no cluster reaches c_min: regular term, interior cells weigh


def test_centre_curve_equals_the_registered_frame_arrays():
    rg = np.random.default_rng(3)
    y = two_clusters()
    s = (2.0 * y + rg.normal(size=y.shape)).astype(np.float64)
    loss, fa, ok = A.frame_curves(s, y, ["centre", "kappa0"])
    ref_loss, ref_fa, _, _, ref_ok = G.frame_arrays(s, y)
    assert ok == ref_ok and np.array_equal(loss["centre"], ref_loss) and np.array_equal(fa, ref_fa)
    assert not np.array_equal(loss["centre"], loss["kappa0"])


def build(tmp_path):
    lodo = tmp_path / "lodo"
    for d in (HELD, OTHER):
        os.makedirs(lodo / d / "runs" / "seed2026", exist_ok=True)
    write_part(str(lodo / HELD / "runs" / "seed2026"), "test", HELD, 3, 1)
    write_part(str(lodo / HELD / "runs" / "seed2026"), "val", OTHER, 4, 2)
    new = tmp_path / "new"
    for i, d in enumerate(RB.pools(CFG, [], HELD)["unseen_15"]):
        write_part(str(new / HELD / "b0" / d / "seed2026"), "test", d, 4, 10 + i)
    return str(lodo), str(new)


def test_centre_row_equals_the_registered_drive_rule_and_identity_check(tmp_path):
    lodo, new = build(tmp_path)
    rows = A.net_rows(HELD, 2026, lodo, new, CFG, 0.3, 1, ["centre", "kappa0", "cmin4"])
    reg = [r for r in RB.net_rows(HELD, 2026, lodo, new, CFG, [0.3], 1) if r["pool"] == "primary_25" and r["variant"] == "crc_drive"]
    assert len(reg) == 1 and len(rows) == 3
    c = rows[0]
    assert c["variant"] == "centre" and c["n_units"] == 16 and c["k"] == reg[0]["k"]
    assert abs(c["own_ratio"] - reg[0]["loss_ratio"]) < 1e-12 and abs(c["pfa"] - reg[0]["pfa"]) < 1e-12 and c["own_ratio"] == c["ref_ratio"]
    assert A.check_identity(rows, [dict(r, alpha=str(r["alpha"]), seed=str(r["seed"])) for r in reg]) == 1
    bad = [dict(r, alpha=str(r["alpha"]), seed=str(r["seed"]), loss_ratio=str(r["loss_ratio"] + 1e-6)) for r in reg]
    with pytest.raises(SystemExit):
        A.check_identity(rows, bad)
    s = {r["variant"]: r for r in A.summarise(rows)}
    assert s["centre"]["nets"] == 1 and s["centre"]["own_ratio"] == c["own_ratio"] and set(s) == {"centre", "kappa0", "cmin4"}
