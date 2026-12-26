"""Known-answer test of the gate-off patch: every frame becomes a clean frame and faulty frames feed the queue."""
import numpy as np
import pytest

import addendum_gate_off as A
import g3_boreas as G
import sa_cmr_core as C
from tests.test_g3 import one_cell_curves


@pytest.fixture(autouse=True)
def restore_gate():
    original = C.SensorHealthGate.__dict__["fit"]
    yield
    C.SensorHealthGate.fit = original


def toy():
    N = 120
    L = one_cell_curves(np.full(N, -30.0))
    base = dict(loss=L, fa=np.zeros_like(L), feats=np.zeros((N, 4)), valid=np.ones(N, bool))
    cal = dict(base, ratio=np.full(N, 0.3))
    stream = dict(base, ratio=np.where(np.arange(N) % 4 == 0, 0.9, 0.3))          # every 4th frame has a faulty near-range ratio
    stream["loss"] = L.copy()
    stream["loss"][::4, 1:] = 1.0                                                  # a faulty frame has loss 1 at every finite threshold
    return cal, stream


def test_gate_on_drops_faulty_frames_and_gate_off_keeps_all():
    cal, stream = toy()
    on = {r["method"]: r for r in G.run_methods(cal, stream, 0.3, delays=(0,), rho_grid=(1.5,))}
    assert on["static"]["n_clean"] == 90 and on["static"]["n_valid"] == 120           # 30 faulty frames are not clean
    A.gate_off()
    off = {r["method"]: r for r in G.run_methods(cal, stream, 0.3, delays=(0,), rho_grid=(1.5,))}
    assert off["static"]["n_clean"] == 120
    assert off["aci_unclipped_d0"]["pfa"] != on["aci_unclipped_d0"]["pfa"] or off["aci_unclipped_d0"]["deg_rate"] != on["aci_unclipped_d0"]["deg_rate"]
