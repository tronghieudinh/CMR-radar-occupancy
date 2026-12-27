"""Known-answer tests for the selection/calibration split of addendum B27 (synthetic loss curves with a closed-form threshold)."""
import numpy as np
import pytest

import addendum_radial_selection_split as A
import tn1_tn2_radial_val as T

K = len(T.GRID)
RAMP = np.concatenate(([0.0], np.arange(K - 1) / (K - 2)))      # 0 at -inf, rising to 1 at the last grid value
SLOPE = {n: 1.0 + 0.1 * i for i, n in enumerate(A.GRID_VARIANTS)}    # candidate i has loss SLOPE_i * ramp (capped at 1)


@pytest.fixture(autouse=True)
def restore_variants():
    saved = dict(T.VARIANTS)
    yield
    T.VARIANTS.clear()
    T.VARIANTS.update(saved)


def synthetic(n_val_units=18, n_test_units=4, per=2):
    N = (n_val_units + n_test_units) * per
    cur = {n: np.tile(np.minimum(1.0, SLOPE[n] * RAMP), (N, 1)) for n in A.GRID_VARIANTS}
    cur["fa_roi"] = np.tile(1.0 - RAMP, (N, 1))
    cur["miss_roi"] = np.tile(RAMP, (N, 1))
    unit = lambda j: (j * per, (j + 1) * per)
    return dict(ids=[str(i) for i in range(N)], cur=cur, slices=[unit(j) for j in range(n_val_units)],
                test_units=[[unit(n_val_units + j)] for j in range(n_test_units)])


def test_grid_has_twelve_registered_candidates_including_the_registered_one():
    assert len(A.GRID_VARIANTS) == 12 and A.REGISTERED in A.GRID_VARIANTS
    reg = A.GRID_VARIANTS[A.REGISTERED]
    assert (reg["r0"], reg["mu"], reg["beta"], reg["r_max"]) == (25.0, 0.5, 0.5, 50.0)
    A.use_grid_variants()
    assert set(T.VARIANTS) == set(A.GRID_VARIANTS)


def test_choose_prefers_lowest_pfa_among_candidates_that_meet_the_constraint():
    sel = {"a": (0.05, 0.30), "b": (0.07, 0.20), "c": (0.09, 0.10)}
    assert A.choose(sel, 0.08) == ("b", True)                    # c has the lowest PFA but violates the constraint
    assert A.choose(sel, 0.04) == ("a", False)                   # none qualifies: lowest own loss
    assert A.choose({"a": (0.05, 0.2), "b": (0.05, 0.2)}, 0.08) == ("a", True)   # ties go to the first


def test_split_row_closed_form_threshold_and_selection():
    P = synthetic()
    names = list(A.GRID_VARIANTS)
    cal, sel = P["slices"][:12], P["slices"][12:18]
    row = A.split_row(P, cal, sel, P["test_units"], 0.08, names)
    # n = 12 units with the same curve: threshold = largest k with (1 + 12 * loss_k) / 13 <= alpha, loss_k = slope * ramp_k
    c = (0.08 * 13 - 1) / 12
    for n in ("r15_m0.00", A.REGISTERED):
        k = max(j for j in range(K) if min(1.0, SLOPE[n] * RAMP[j]) <= c + 1e-15)
        if n == A.REGISTERED:
            assert row["registered_k"] == k
            assert row["registered_own_ratio_pooled"] == pytest.approx(min(1.0, SLOPE[n] * RAMP[k]) / 0.08)
    assert row["chosen"] == "r15_m0.00"                           # the smallest slope reaches the largest threshold and the lowest PFA
    assert row["constraint_met"] == 1 and row["chosen_pfa"] <= row["registered_pfa"] + 1e-15
    assert row["chosen_r0"] == 15.0 and row["chosen_mu"] == 0.0
    assert row["chosen_own_ratio_rec"] == pytest.approx(row["chosen_own_ratio_pooled"])    # identical units: both averages coincide


def test_network_rows_count_and_disjointness():
    P = synthetic()
    rows = A.network_rows(P, "run0")
    assert len(rows) == A.N_SPLITS * len(A.ALPHAS) and {r["n_cal"] for r in rows} == {12} and {r["n_sel"] for r in rows} == {6}
    again = A.network_rows(P, "run0")
    assert [r["chosen"] for r in rows] == [r["chosen"] for r in again]          # fixed seed: same splits


def test_identity_rows_and_check():
    P = synthetic()
    ident = A.identity_rows(P, "run0")
    c = (0.08 * 19 - 1) / 18
    k = max(j for j in range(K) if min(1.0, SLOPE[A.REGISTERED] * RAMP[j]) <= c + 1e-15)
    assert ident[0]["own_loss"] == pytest.approx(min(1.0, SLOPE[A.REGISTERED] * RAMP[k])) and ident[0]["pfa_roi"] == pytest.approx(1 - RAMP[k])
    reg = [dict(run="run0", alpha=str(r["alpha"]), tier="record", variant="V3a", split="0", own_loss=str(r["own_loss"]), pfa_roi=str(r["pfa_roi"])) for r in ident]
    assert A.check_identity(ident, reg) == 2
    reg[0]["own_loss"] = str(float(reg[0]["own_loss"]) + 1e-6)
    with pytest.raises(SystemExit):
        A.check_identity(ident, reg)


def test_summary_means_and_paired_difference():
    P = synthetic()
    rows = A.network_rows(P, "run0")
    s = {r["alpha"]: r for r in A.summarise(rows)}
    assert set(s) == {0.08, 0.10} and s[0.08]["rows"] == A.N_SPLITS
    assert s[0.08]["pfa_chosen_minus_registered"] <= 1e-12                      # the chosen candidate never has a higher PFA here
    assert s[0.08]["share_registered_chosen"] == 0.0
