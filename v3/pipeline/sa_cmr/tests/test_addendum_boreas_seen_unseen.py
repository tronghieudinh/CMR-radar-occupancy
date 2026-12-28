"""Known-answer tests for the seen/unseen paired comparison of addendum B37 (synthetic data)."""
import numpy as np
import pytest

import addendum_boreas_seen_unseen as SU


def pk(ids, loss, fa=None):
    loss = np.array(loss, float).reshape(len(ids), -1)
    return dict(ids=ids, loss=loss, fa=loss * 0 if fa is None else np.array(fa, float).reshape(len(ids), -1))


def test_pairs_use_only_frames_of_the_seen_network_and_match_ids():
    unseen = {("A", 1): pk(["f0", "f1", "f2", "f3"], [[.1, .2, .3], [.1, .2, .3], [.5, .6, .7], [.9, .9, .9]])}
    seen = {("B", 1): {"A": pk(["f2", "f3"], [[.4, .6, .8], [.8, .8, .8]]), "B": pk(["x"], [[0, 0, 0]])}}
    rows = SU.paired_rows(unseen, seen)
    assert len(rows) == 3 and {r["threshold"] for r in rows} == set(SU.NAMES)
    r = [x for x in rows if x["threshold"] == "logit0"][0]
    assert r["loss_seen"] == pytest.approx(0.6) and r["loss_unseen"] == pytest.approx(0.7) and r["n_frames"] == 2


def test_frame_missing_from_the_unseen_test_part_stops_the_run():
    unseen = {("A", 1): pk(["f0"], [[0, 0, 0]])}
    with pytest.raises(SystemExit):
        SU.paired_rows(unseen, {("B", 1): {"A": pk(["zz"], [[0, 0, 0]])}})


def test_summary_relative_difference_and_sign_test():
    rows = [dict(drive=d, seed=1, seen_net="B", threshold=t, n_frames=10, loss_seen=0.9 * 0.5, loss_unseen=0.5,
                 fa_seen=0.3, fa_unseen=0.2) for d in "ABCD" for t in SU.NAMES]
    s = SU.summarise(rows)[0]
    assert s["mean_rel_diff"] == pytest.approx(-0.1) and s["n_seen_lower"] == 4 and s["n_informative"] == 4
    assert s["sign_p"] == pytest.approx(2 / 16 * 1) and s["mean_fa_diff"] == pytest.approx(0.1)


def test_sign_test_values():
    assert SU.sign_test_p(5, 10) == 1.0 and SU.sign_test_p(0, 10) == pytest.approx(2 / 1024)


def test_identity_check_detects_a_changed_loss():
    reg = [dict(held_out="A", seed="1", pool="primary_25", variant="crc_drive", alpha=str(a), loss_ratio=str(0.5 / a)) for a in (0.08, 0.12)]
    ok = {("A", 1): pk(["f0", "f1"], [[0, .5, .5], [0, .5, .5]])}
    assert SU.check_identity(ok, reg) == 2
    bad = {("A", 1): pk(["f0", "f1"], [[0, .5, .6], [0, .5, .6]])}
    with pytest.raises(SystemExit):
        SU.check_identity(bad, reg)


def test_thresholds_read_registered_k():
    reg = [dict(held_out="A", seed="1", pool="primary_25", variant="crc_drive", alpha=str(a), k=str(k)) for a, k in ((0.08, 10), (0.12, 20))]
    ks = SU.thresholds(reg, "A", 1)
    assert list(ks[1:]) == [10, 20]
    with pytest.raises(SystemExit):
        SU.thresholds(reg, "B", 1)


def test_networks_on_disk_pair_up(tmp_path):
    import os
    from test_registered_boreas import write_part
    A, B = "boreas-2021-04-08-12-44", "boreas-2021-05-06-13-19"
    for held, other, sd in ((A, B, 1), (B, A, 5)):
        run = str(tmp_path / held / "runs" / "seed2026")
        os.makedirs(run)
        write_part(run, "test", held, 4, sd)
        write_part(run, "val", other, 3, sd + 1)
    reg = [dict(held_out=h, seed="2026", pool="primary_25", variant="crc_drive", alpha=str(a), k=str(k), loss_ratio="0")
           for h in (A, B) for a, k in ((0.08, 150), (0.12, 200))]
    packs = {(h, 2026): SU.net_packs(h, 2026, str(tmp_path), reg) for h in (A, B)}
    rows = SU.paired_rows({k: v[0] for k, v in packs.items()}, {k: v[1] for k, v in packs.items()})
    assert len(rows) == 2 * 3 and {r["drive"] for r in rows} == {A, B} and all(r["n_frames"] == 3 for r in rows)
