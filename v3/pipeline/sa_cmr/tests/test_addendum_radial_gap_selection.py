"""Known-answer tests for the gap selection of addendum B46 (synthetic folders and curves)."""
import numpy as np
import pytest

import addendum_radial_gap_selection as G


def write_run(path, n_rec=2, per=60):
    """Alternating frames: one occupied cell whose logit is -10 on even frames and +10 on odd ones (loss alternates 1/0)."""
    import os
    os.makedirs(path)
    n = n_rec * per
    lg = np.zeros((n, 4, 3), np.float32); lb = np.zeros((n, 4, 3), np.uint8)
    lb[:, 0, 0] = 1
    lg[:, 0, 0] = np.where(np.arange(n) % 2 == 0, -10.0, 10.0)
    np.save(f"{path}/sel_logits.npy", lg); np.save(f"{path}/sel_labels.npy", lb)
    open(f"{path}/frame_ids_sel.txt", "w").write("\n".join(f"RECORD@2020-11-22_12.00.0{r}_{k:06d}" for r in range(n_rec) for k in range(per)))  # overwrite-ok: test data in a temporary folder


def test_alternating_loss_has_acf_minus_one_at_lag_one_and_plus_one_at_lag_two(tmp_path):
    write_run(str(tmp_path / "run"))
    res = G.run_acf(str(tmp_path / "run"), "sel", alphas=(0.6,), dr=1.0)
    w, cnt, loss, segs = res[0.6]
    assert set(np.unique(loss)) == {0.0, 1.0} and len(segs) == 2
    assert w[0] == pytest.approx(1.0) and w[1] < -0.95 and w[2] > 0.95
    assert cnt[1] == 2 * 59


def test_first_crossing_and_sustained_rule_on_a_given_curve():
    acf = np.array([1.0, 0.5, 0.2, 0.05, 0.3, 0.05, 0.02, 0.01] + [0.0] * 53)
    a = {0.04: acf, 0.08: acf}
    assert G.first_crossing(a) == 3
    assert G.sustained_crossing(a) == 5
    assert G.first_crossing({0.04: acf, 0.08: np.where(np.arange(61) == 3, 0.5, acf)}) == 5      # both alphas must agree
    assert G.first_crossing({0.04: np.ones(61)}) is None and G.sustained_crossing({0.04: np.ones(61)}) is None


def test_mean_acf_averages_over_networks():
    nets = [{0.04: (np.array([1.0, 0.2]), None, None, None)}, {0.04: (np.array([1.0, 0.4]), None, None, None)}]
    assert G.mean_acf(nets, alphas=(0.04,))[0.04] == pytest.approx([1.0, 0.3])


def test_bootstrap_is_reproducible_and_exact_for_identical_recordings(tmp_path):
    for i in range(2):
        write_run(str(tmp_path / f"r{i}"))
    nets = [G.run_acf(str(tmp_path / f"r{i}"), "sel", alphas=(0.6,), dr=1.0) for i in range(2)]
    a = G.bootstrap_g(nets, n_boot=20, alphas=(0.6,))
    b = G.bootstrap_g(nets, n_boot=20, alphas=(0.6,))
    assert a == b
    # every resample of two identical alternating recordings has lag-2 ACF near one, so the first lag with ACF <= 0.1 is lag 1 (negative ACF)
    assert set(a) == {1}


def test_quantiles_ignore_missing_crossings():
    q, none = G.quantiles([10, 12, None, 20, 14])
    assert none == 1 and q["q50"] == pytest.approx(13.0) and q["q5"] == pytest.approx(10.3) and q["q95"] == pytest.approx(19.1)


def test_identity_check_compares_at_the_archived_decimals(tmp_path):
    p = tmp_path / "ref.csv"
    p.write_text("run,alpha,lag,acf_within\nr,0.04,3,0.1234\n")  # overwrite-ok: test data in a temporary folder
    assert G.check_acf_identity([dict(run="r", alpha=0.04, lag=3, acf_within=0.1234)], str(p)) == 1
    with pytest.raises(SystemExit):
        G.check_acf_identity([dict(run="r", alpha=0.04, lag=3, acf_within=0.1300)], str(p))
    with pytest.raises(SystemExit):
        G.check_acf_identity([dict(run="r", alpha=0.04, lag=4, acf_within=0.1234)], str(p))


def test_b42_identity_uses_the_gap_15_rows_only():
    reg = [dict(run="a", tier="sub15", variant="V3a", split="0", alpha="0.04", alpha_veh="", own_loss="0.002", pfa_roi="0.3")]
    import csv
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tn2.csv")
        with open(path, "w", newline="") as f:  # overwrite-ok: test data in a temporary folder
            w = csv.DictWriter(f, fieldnames=list(reg[0])); w.writeheader(); w.writerows(reg)
        rows = [dict(run="a", gap=15, alpha=0.04, own_ratio_pooled=0.05, pfa=0.3), dict(run="a", gap=10, alpha=0.04, own_ratio_pooled=9.0, pfa=0.9)]
        assert G.check_b42_identity(rows, path) == 1
        rows[0]["pfa"] = 0.31
        with pytest.raises(SystemExit):
            G.check_b42_identity(rows, path)


def test_summary_counts_networks_over_one():
    rows = [dict(gap=15, alpha=0.04, n_units=70, feasible=1, own_ratio_rec=x, pm_ratio=0.1, pfa=0.3) for x in (0.2, 1.3)]
    s = G.summarise(rows)[0]
    assert s["own_rec_networks_over_1"] == 1 and s["own_rec_max_network"] == 1.3 and s["own_ratio_rec"] == pytest.approx(0.75)
