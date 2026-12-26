"""Known-answer tests for the unseen-10 calibration pool of addendum B14 (synthetic LODO folders)."""
import os

import pytest

import addendum_boreas_unseen10 as U
import registered_boreas as RB
from test_registered_boreas import CFG, write_part

HELD, OTHER = "boreas-2021-04-08-12-44", "boreas-2021-05-06-13-19"


def test_unseen10_is_the_extra_drives_without_remnant_snow():
    d = U.unseen10_drives(CFG)
    originals = [HELD, OTHER]
    p = RB.pools(CFG, originals, HELD)
    assert len(d) == 10 and len(set(d)) == 10 and set(d) < set(p["unseen_15"])
    assert not set(d) & {"boreas-2020-11-26-13-58", "boreas-2021-01-15-12-17", "boreas-2021-01-19-15-08", "boreas-2021-03-02-13-38", "boreas-2021-03-23-12-43"}
    assert not set(d) & set(originals)


def build(tmp_path):
    lodo = tmp_path / "lodo"
    for i, d in enumerate((HELD, OTHER)):
        os.makedirs(lodo / d / "runs" / "seed2026", exist_ok=True)
    write_part(str(lodo / HELD / "runs" / "seed2026"), "test", HELD, 3, 1)
    write_part(str(lodo / HELD / "runs" / "seed2026"), "val", OTHER, 4, 2)
    new = tmp_path / "new"
    for i, d in enumerate(RB.pools(CFG, [], HELD)["unseen_15"]):
        write_part(str(new / HELD / "b0" / d / "seed2026"), "test", d, 4, 10 + i, shift=0.1 * (i % 3))
    return str(lodo), str(new)


def test_unseen15_rows_equal_the_registered_driver_and_unseen10_has_ten_units(tmp_path):
    lodo, new = build(tmp_path)
    mine = U.net_rows(HELD, 2026, lodo, new, CFG, [0.3], 1)
    ref = [r for r in RB.net_rows(HELD, 2026, lodo, new, CFG, [0.3], 1) if r["pool"] == "unseen_15"]
    got = [r for r in mine if r["pool"] == "unseen_15"]
    assert len(got) == len(ref) == 4
    for a, b in zip(sorted(got, key=lambda r: r["variant"]), sorted(ref, key=lambda r: r["variant"])):
        assert a["variant"] == b["variant"] and a["k"] == b["k"] and abs(a["loss_ratio"] - b["loss_ratio"]) < 1e-12 and abs(a["pfa"] - b["pfa"]) < 1e-12
    units = {r["variant"]: r["n_units"] for r in mine if r["pool"] == "unseen_10"}
    assert units["crc_drive"] == 10 and {r["n_units"] for r in mine if r["pool"] == "unseen_15" and r["variant"] == "crc_drive"} == {15}
    assert U.check_identity(mine, [dict(r, alpha=str(r["alpha"]), seed=str(r["seed"])) for r in ref]) == 4


def test_identity_check_stops_on_a_difference_or_a_missing_row():
    row = dict(held_out="d", seed=1, pool="unseen_15", variant="crc_drive", alpha=0.12, loss_ratio=0.5, pfa=0.2)
    reg = [dict(held_out="d", seed="1", pool="unseen_15", variant="crc_drive", alpha="0.12", loss_ratio="0.5", pfa="0.2")]
    assert U.check_identity([row], reg) == 1
    with pytest.raises(SystemExit):
        U.check_identity([dict(row, pfa=0.2 + 1e-6)], reg)
    with pytest.raises(SystemExit):
        U.check_identity([dict(row, held_out="e")], reg)
    with pytest.raises(SystemExit):
        U.check_identity([dict(row, pool="unseen_10")], reg)
