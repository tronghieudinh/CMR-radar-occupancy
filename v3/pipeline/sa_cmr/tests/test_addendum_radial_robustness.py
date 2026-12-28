"""Known-answer tests for the day, gap and separately fitted temperature analyses of addendum B33 (synthetic curves with a closed-form threshold)."""
import numpy as np
import pytest

import addendum_radial_robustness as A
import tn1_tn2_radial_val as T

K = len(T.GRID)
RAMP = np.concatenate(([0.0], np.arange(K - 1) / (K - 2)))      # 0 at -inf, rising to 1 at the last grid value


@pytest.fixture(autouse=True)
def restore_variants():
    saved = dict(T.VARIANTS)
    yield
    T.VARIANTS.clear()
    T.VARIANTS.update(saved)


def synthetic(days, per=2, slope=1.0):
    """Recordings with ids that carry the day; the first 18 are validation recordings and the rest test recordings (one segment each)."""
    n_units = len(days)
    N = n_units * per
    ids = [f"RECORD@{days[j]}_12.00.{j:02d}_{i:06d}" for j in range(n_units) for i in range(per)]
    cur = {"V3a": np.tile(np.minimum(1.0, slope * RAMP), (N, 1)), "V1": np.tile(RAMP, (N, 1)),
           "fa_roi": np.tile(1.0 - RAMP, (N, 1)), "miss_roi": np.tile(RAMP, (N, 1))}
    unit = lambda j: (j * per, (j + 1) * per)
    nv = min(18, n_units)
    return dict(ids=ids, cur=cur, slices=[unit(j) for j in range(nv)], test_units=[[unit(j)] for j in range(nv, n_units)])


def test_day_of_reads_the_date_of_the_recording():
    P = synthetic(["2020-11-21"] * 3 + ["2020-11-22"] * 2)
    assert [A.day_of(P, u) for u in P["slices"]] == ["2020-11-21"] * 3 + ["2020-11-22"] * 2


def test_units_with_gap_count_blocks_and_respect_the_gap():
    slices = [(0, 100), (100, 160)]
    for g in (0, 5, 15):
        units = A.units_with_gap(slices, g)
        by_rec = {}
        for a, b in units:
            assert b - a == 20
            by_rec.setdefault(a // 100 if a < 100 else 1, []).append((a, b))
        for blocks in by_rec.values():
            assert all(blocks[i + 1][0] - blocks[i][1] >= g for i in range(len(blocks) - 1))
    assert len(A.units_with_gap(slices, 0)) == 5 + 3                   # 100 frames: 5 blocks; 60 frames: 3 blocks
    assert [len(A.units_with_gap(slices, g)) for g in (0, 5, 10, 15, 20, 25, 30)] == sorted([len(A.units_with_gap(slices, g)) for g in (0, 5, 10, 15, 20, 25, 30)], reverse=True)


def test_evaluate_closed_form_threshold_and_metrics():
    P = synthetic(["2020-11-22"] * 24 + ["2020-11-21"] * 10)
    cal, test = P["slices"][:12], P["test_units"]
    r = A.evaluate(P, cal, test, 0.08, "V1")
    c = (0.08 * 13 - 1) / 12                                           # mean calibration loss allowed with 12 units
    k = max(j for j in range(K) if RAMP[j] <= c + 1e-15)
    assert r["k"] == k and r["feasible"] == 1
    assert r["own_ratio_rec"] == pytest.approx(RAMP[k] / 0.08) and r["pfa"] == pytest.approx(1 - RAMP[k]) and r["pm_ratio"] == pytest.approx(RAMP[k] / 0.08)
    assert A.evaluate(P, cal[:5], test, 0.08, "V1")["feasible"] == 0   # 5 units: 1/6 > 0.08, infeasible (all-obstacle mask)


def test_day_rows_split_by_day_and_use_the_same_sizes_for_random_splits():
    days = ["2020-11-22"] * 24 + ["2020-11-21"] * 10
    P = synthetic(days)
    rows = A.day_rows(P, "run0", n_random=3)
    day = [r for r in rows if r["kind"] == "day"]
    rnd = [r for r in rows if r["kind"] == "random"]
    assert {(r["direction"], r["n_cal"], r["n_test"]) for r in day} == {("2020-11-22->2020-11-21", 24, 10), ("2020-11-21->2020-11-22", 10, 24)}
    assert {r["alpha"] for r in day if r["n_cal"] == 24} == {0.06, 0.08, 0.10} and {r["alpha"] for r in day if r["n_cal"] == 10} == {0.10, 0.12}
    assert all(r["n_cal"] + r["n_test"] == 34 for r in rnd) and len(rnd) == 3 * len(day)
    assert all(r["feasible"] == 1 for r in day)
    s = A.summarise(rows, "day")
    assert {x["kind"] for x in s} == {"day", "random"}


def test_gap_rows_cover_every_gap_and_alpha():
    P = synthetic(["2020-11-22"] * 18 + ["2020-11-21"] * 6, per=60)
    rows = A.gap_rows(P, "run0", gaps=(0, 15), alphas=(0.08,))
    assert [(r["gap"], r["alpha"]) for r in rows] == [(0, 0.08), (15, 0.08)]
    assert rows[0]["n_units"] > rows[1]["n_units"] > 0


def test_check_identity_compares_with_the_registered_rows():
    ident = [dict(run="r", tier="record", alpha=0.08, variant="V3a", own_loss=0.01, pfa_roi=0.2)]
    reg = [dict(run="r", tier="record", alpha="0.08", variant="V3a", split="0", own_loss="0.01", pfa_roi="0.2")]
    assert A.check_identity(ident, reg) == 1
    reg[0]["pfa_roi"] = "0.2000001"
    with pytest.raises(SystemExit):
        A.check_identity(ident, reg)
