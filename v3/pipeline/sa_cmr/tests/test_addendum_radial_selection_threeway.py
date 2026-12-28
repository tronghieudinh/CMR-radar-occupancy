"""Known-answer tests for the three-way selection analysis of addendum B42 (synthetic curves, as in the B27 tests)."""
import numpy as np
import pytest

import addendum_radial_selection_split as S
import addendum_radial_selection_stability as A
import addendum_radial_selection_threeway as W
import tn1_tn2_radial_val as T

K = len(T.GRID)
RAMP = np.concatenate(([0.0], np.arange(K - 1) / (K - 2)))


@pytest.fixture(autouse=True)
def restore_grid():
    saved = (dict(S.GRID_VARIANTS), S.R0S, S.MUS, dict(T.VARIANTS))
    yield
    S.GRID_VARIANTS.clear(); S.GRID_VARIANTS.update(saved[0]); S.R0S, S.MUS = saved[1], saved[2]
    T.VARIANTS.clear(); T.VARIANTS.update(saved[3])


def synthetic(n_cal=18, n_sel=6, n_test=4, per=2):
    A.use_extended_grid()
    N = (n_cal + n_sel + n_test) * per
    slope = {n: 1.0 + 0.1 * i for i, n in enumerate(S.GRID_VARIANTS)}
    cur = {n: np.tile(np.minimum(1.0, slope[n] * RAMP), (N, 1)) for n in S.GRID_VARIANTS}
    cur["fa_roi"] = np.tile(1.0 - RAMP, (N, 1)); cur["miss_roi"] = np.tile(RAMP, (N, 1))
    unit = lambda j: (j * per, (j + 1) * per)
    P = dict(ids=[str(i) for i in range(N)], cur=cur, slices=[unit(j) for j in range(n_cal)],
             test_units=[[unit(n_cal + n_sel + j)] for j in range(n_test)])
    return P, [[unit(n_cal + j)] for j in range(n_sel)]


def test_rows_have_one_line_per_alpha_with_the_roles_counted():
    P, sel = synthetic()
    rows = W.network_rows(P, sel, "net")
    assert [r["alpha"] for r in rows] == list(W.ALPHAS)
    assert all(r["n_cal"] == 18 and r["n_sel"] == 6 and r["n_test"] == 4 for r in rows)


def test_candidate_with_lowest_pfa_that_meets_the_constraint_is_chosen():
    P, sel = synthetic()
    rows = W.network_rows(P, sel, "net", alphas=(0.10,))
    names = list(S.GRID_VARIANTS)
    # the loss is slope_i * ramp: a flatter candidate (smaller slope) reaches a higher threshold, hence a lower PFA; the first is flattest
    assert rows[0]["chosen"] == names[0]


def test_summary_counts_networks_over_one():
    rows = [dict(alpha=0.08, chosen="r25_m0.50", r2_chosen="r25_m0.50", r2_r0=25.0, r2_mu=0.5, r2_yard_ratio_rec=y, r2_own_ratio_pooled=0.1, r2_pfa=0.2, r2_pm_roi=0.0, constraint_met=1, chosen_r0=25.0, chosen_mu=0.5, chosen_own_ratio_rec=x, chosen_pfa=0.1,
                 registered_own_ratio_rec=y, registered_pfa=0.2, registered_pm_roi=0.1, chosen_pm_roi=0.1) for x, y in ((0.5, 0.4), (1.2, 0.9))]
    s = W.summarise(rows)[0]
    assert s["chosen_networks_over_1"] == 1 and s["registered_networks_over_1"] == 0 and s["share_registered_chosen"] == 1.0
    assert s["pfa_chosen_minus_registered"] == pytest.approx(-0.1)


def test_common_yardstick_rule_picks_the_lowest_pfa_among_candidates_that_meet_the_registered_loss():
    P, sel = synthetic()
    names, al = list(S.GRID_VARIANTS), 0.10
    row = W.common_yardstick_row(P, P["slices"], sel, P["test_units"], al, names)
    k = S.calibrate(P, P["slices"], al, names)
    fs = S.frames_of(sel)
    yard = {n: P["cur"][S.REGISTERED][fs, k[n]].mean() for n in names}
    pfa = {n: P["cur"]["fa_roi"][fs, k[n]].mean() for n in names}
    feasible = [n for n in names if yard[n] <= al + 1e-12]
    assert feasible and row["r2_constraint_met"] == 1
    assert pfa[row["r2_chosen"]] == min(pfa[n] for n in feasible) and yard[row["r2_chosen"]] <= al + 1e-12
    assert row["r2_sel_yard_ratio"] <= 1.0 + 1e-9


def test_rule_r2_differs_from_the_rule_of_b27_in_the_same_synthetic_data():
    P, sel = synthetic()
    row = W.network_rows(P, sel, "net", alphas=(0.10,))[0]
    assert row["chosen"] != row["r2_chosen"]
