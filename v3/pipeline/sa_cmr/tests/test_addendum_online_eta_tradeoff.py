"""Known-answer tests for the step-size trade-off of addendum B35c."""
import numpy as np
import pytest

import addendum_online_eta_tradeoff as A
import g3_boreas as G
from tests.test_g3 import one_cell_curves


def toy():
    N = 200
    L = one_cell_curves(np.full(N, -30.0))
    base = dict(loss=L, fa=np.zeros_like(L), feats=np.zeros((N, 4)), valid=np.ones(N, bool))
    cal = dict(base, ratio=np.full(N, 0.3))
    stream = dict(base, ratio=np.full(N, 0.3))
    return cal, stream


def test_rows_reproduce_the_registered_policies_and_cover_every_step_size():
    cal, stream = toy()
    ref = {r["method"]: r for r in G.run_methods(cal, stream, 0.3, eta=0.02, delays=(40,), rho_grid=(1.5,))}
    rows = A.eta_rows(cal, stream, "d", "rain", 2026, alpha=0.3)
    by = {r["setting"]: r for r in rows}
    assert set(by) == {"static"} | {f"eta_{e}" for e in A.ETAS}
    assert by["static"]["ratio_clean"] == pytest.approx(ref["static"]["ratio_clean"], abs=1e-12)
    assert by["eta_0.02"]["ratio_clean"] == pytest.approx(ref["aci_unclipped_d40"]["ratio_clean"], abs=1e-12)
    assert by["eta_0.02"]["pfa"] == pytest.approx(ref["aci_unclipped_d40"]["pfa"], abs=1e-12)
    registered = [dict(drive="d", seed="2026", pool="clear_15", alpha="0.3", method=m, ratio_clean=str(r["ratio_clean"]), pfa=str(r["pfa"])) for m, r in ref.items()]
    assert A.check_identity(rows, registered, alpha=0.3) == 2
    bad = [dict(r, pfa=str(float(r["pfa"]) + 1e-6)) for r in registered]
    with pytest.raises(SystemExit):
        A.check_identity(rows, bad, alpha=0.3)


def test_summary_averages_over_seeds_then_drives():
    rows = [dict(seed=s, drive=d, weather_class="rain", setting="static", eta="", ratio_clean=v, pfa=p, deg_rate=0.0, n_clean=10)
            for s, d, v, p in [(1, "a", 1.0, 0.1), (2, "a", 3.0, 0.3), (1, "b", 5.0, 0.5), (2, "b", 5.0, 0.5)]]
    (s,) = A.summarise(rows)
    assert s["ratio_clean"] == pytest.approx((2.0 + 5.0) / 2) and s["pfa"] == pytest.approx((0.2 + 0.5) / 2) and s["drives"] == 2
    assert s["median_ratio_clean"] == pytest.approx(3.5)
