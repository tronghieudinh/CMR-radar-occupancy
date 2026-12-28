"""Known-answer tests for the selection stability analysis of addendum B40 (no logits needed)."""
import pytest

import addendum_radial_selection_stability as A
import addendum_radial_selection_split as S
import tn1_tn2_radial_val as T


@pytest.fixture(autouse=True)
def restore_grid():
    """The analysis replaces the candidate grid of the B27 module in place; put it back after each test."""
    saved = (dict(S.GRID_VARIANTS), S.R0S, S.MUS, dict(T.VARIANTS))
    yield
    S.GRID_VARIANTS.clear(); S.GRID_VARIANTS.update(saved[0]); S.R0S, S.MUS = saved[1], saved[2]
    T.VARIANTS.clear(); T.VARIANTS.update(saved[3])


def test_extended_grid_has_thirty_candidates_and_contains_the_registered_one():
    A.use_extended_grid()
    assert len(S.GRID_VARIANTS) == 30 and S.REGISTERED in S.GRID_VARIANTS
    assert S.GRID_VARIANTS["r5_m0.90"] == dict(r_max=50.0, r0=5.0, mu=0.9, beta=0.5)


def test_leave_one_out_counts_only_changes_of_the_choice():
    units = [3, 3, 3, 1, 3]                   # rule: the majority value; removing the single 1 leaves the choice, removing a 3 too
    full, changed, n = A.leave_one_out_stability(lambda u: max(set(u), key=u.count), units)
    assert (full, changed, n) == (3, 0, 5)
    units = [1, 1, 2, 2, 2]                   # majority 2; removing any 2 leaves a tie that goes to 1, so three subsets change
    full, changed, n = A.leave_one_out_stability(lambda u: sorted(set(u), key=lambda v: (-u.count(v), v))[0], units)
    assert full == 2 and changed == 3 and n == 5
    full, changed, n = A.leave_one_out_stability(lambda u: sum(u) > 4, [1, 1, 1, 1, 1])   # sum 5 -> True; leaving one out: 4 -> False
    assert full is True and changed == 5


def test_stability_summary_and_edge_share():
    A.use_extended_grid()
    rows = [dict(run="a", alpha=0.08, full_choice="r5_m0.90", n_changed=0, n_subsets=18, delta_hat=0.0, full_is_registered=0),
            dict(run="b", alpha=0.08, full_choice="r25_m0.50", n_changed=9, n_subsets=18, delta_hat=0.5, full_is_registered=1)]
    s = A.stability_summary(rows)[0]
    assert s["delta_mean"] == pytest.approx(0.25) and s["share_networks_delta0"] == 0.5 and s["share_full_is_registered"] == 0.5
    assert s["share_at_grid_edge"] == 0.5
    assert A.edge_share([dict(chosen_r0=5.0, chosen_mu=0.5), dict(chosen_r0=15.0, chosen_mu=0.5)]) == 0.5



def test_insample_choice_picks_lowest_pfa_among_feasible():
    import numpy as np
    A.use_extended_grid()
    K = len(S.T.GRID)
    ks = np.arange(K)
    names = list(S.GRID_VARIANTS)[:2]
    loss = lambda k0: np.tile((ks > k0).astype(float), (2, 1))      # loss 0 up to grid index k0, then 1
    P = dict(cur={names[0]: loss(800), names[1]: loss(1000), "fa_roi": np.tile(1.0 - ks / K, (2, 1))}, slices=[(0, 1), (1, 2)])
    assert A.insample_choice(P, P["slices"], 0.5, names) == names[1]      # the later threshold has the lower false-alarm rate
