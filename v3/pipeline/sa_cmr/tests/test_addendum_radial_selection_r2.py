"""Known-answer tests for rule R2 on the registered-split networks (addendum B43, synthetic curves)."""
import pytest

import addendum_radial_selection_r2 as R
import addendum_radial_selection_split as S
import tn1_tn2_radial_val as T
from test_addendum_radial_selection_threeway import synthetic


@pytest.fixture(autouse=True)
def restore_grid():
    saved = (dict(S.GRID_VARIANTS), S.R0S, S.MUS, dict(T.VARIANTS))
    yield
    S.GRID_VARIANTS.clear(); S.GRID_VARIANTS.update(saved[0]); S.R0S, S.MUS = saved[1], saved[2]
    T.VARIANTS.clear(); T.VARIANTS.update(saved[3])


def test_rows_per_split_and_alpha_and_disjoint_roles():
    P, _ = synthetic()
    rows = R.network_rows(P, "net", n_splits=3)
    assert len(rows) == 3 * len(R.ALPHAS) and {r["split"] for r in rows} == {0, 1, 2}
    assert all(r["r2_constraint_met"] in (0, 1) for r in rows)


def test_summary_shares_and_maximum_over_networks():
    rows = [dict(run=n, alpha=0.08, r2_chosen=c, r2_r0=r0, r2_mu=mu, r2_constraint_met=1, r2_yard_ratio_rec=y, r2_own_ratio_pooled=0.1, r2_pfa=0.2, r2_pm_roi=0.0)
            for n, c, r0, mu, y in (("a", "r25_m0.50", 25.0, 0.5, 0.4), ("b", "r5_m0.90", 5.0, 0.9, 1.2))]
    s = R.summarise(rows)[0]
    assert s["share_registered_chosen"] == 0.5 and s["share_corner_r5_m0_9"] == 0.5 and s["share_at_grid_edge"] == 0.5
    assert s["share_rows_yard_over_1"] == 0.5 and s["yard_max_over_networks"] == pytest.approx(1.2)
