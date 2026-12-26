"""Known-answer and property tests for g4_planning.py."""
import numpy as np

import g4_planning as G
import tn1_tn2_radial_val as T


def test_geometry_projection_known_cells():
    geo = G.make_geometry()
    # point straight ahead at x = 10.25, y = 0.25: range 10.253 m -> row 25; azimuth 1.4 deg -> col floor(112 - 1.4/0.4) = 108
    ix, iy = int(10.25 / G.RES), int((0.25 + G.Y_HALF) / G.RES)
    assert geo["row"][ix, iy] == int(np.hypot(10.25, 0.25) / T.M_PER_ROW) == 25 and geo["col"][ix, iy] == 108 and geo["inside"][ix, iy]
    assert not geo["inside"][int(0.25 / G.RES), iy + 40]      # lateral 20 m at 0.25 m ahead: outside the +-44.8 deg field of view
    assert not geo["inside"][-1, 0] or geo["row"][-1, 0] < T.ROWS


def test_masks_are_geometry_only_and_nested():
    geo = G.make_geometry()
    K, S, Gg, Kfull = G.masks(geo)
    assert S.any() and Gg.any() and (S <= K).all() and (Gg <= K).all() and (K <= Kfull).all()
    assert geo["X"][K].max() <= G.D_STOP and np.abs(geo["Y"][K]).max() <= G.HALF_W


def test_corridor_start_offset():
    geo = G.make_geometry()
    K, S, Gg, _ = G.masks(geo, 25.0, 3.0, x0=9.0)
    assert geo["X"][K].min() >= 9.0 and geo["X"][S].max() <= 11.0 and np.abs(geo["Y"][K]).max() <= 3.0 and S.any() and Gg.any()


def test_first_crossing_and_step_curves():
    assert G.first_crossing(lambda i: i >= 7, 20) == 7 and G.first_crossing(lambda i: False, 20) == 20
    k = np.array([3, 5, G.KC])
    c = G.step_curves(k, [(0, 3)])
    assert c.shape == (1, G.KC) and abs(c[0, 3] - 1 / 3) < 1e-12 and abs(c[0, 5] - 2 / 3) < 1e-12 and c[0, G.KC - 1] == 2 / 3


def test_frame_job_orderings_and_theorem4_inclusion(tmp_path):
    rg = np.random.default_rng(0)
    N = 6
    lab = np.zeros((N, T.ROWS, T.COLS), np.uint8)
    for i in range(N):
        r = int(rg.integers(30, 60)); c = int(rg.integers(95, 130)); lab[i, r:r + 4, c:c + 6] = 1
    lg = (3.0 * lab + rg.normal(size=lab.shape)).astype(np.float32)
    d = tmp_path / "run"; d.mkdir()
    np.save(d / "val_logits.npy", lg); np.save(d / "val_labels.npy", lab)
    kH, kK, kKG, found, coll = G.frame_job((str(d), 0, N))
    assert (kKG >= kK).all() and (kK >= kH).all()                           # H_KG <= H_K <= H: the loss turns on later
    j = np.arange(G.KC)
    for i in range(N):
        for p in range(2):
            fc = found[i, p] & coll[i, p]
            assert (j[fc] >= kKG[i, p]).all()                               # Found and Coll implies H_KG = 1 (Theorem 4, part 1)
            assert (j[coll[i, p]] >= kK[i, p]).all()
            assert found[i, p, G.KC - 1]                                    # with nothing masked a path exists


# ----------------------------------------------------------------------------- Boreas
def test_boreas_geometry_known_cells():
    geo = G.make_geometry(**G.DATASETS["boreas"])
    ix = int(10.25 / G.RES)
    iy0 = int((0.25 + G.Y_HALF) / G.RES)                      # y = +0.25 (left of the axis)
    assert geo["row"][ix, iy0] == int(np.hypot(10.25, 0.25) / (50.0 / 128)) == 26 and geo["col"][ix, iy0] == 108 and geo["inside"][ix, iy0]
    # 5 m to the left at 10.25 m ahead: azimuth 26.0 deg to the left -> col floor(112 - 26.0 / 0.4464) = 53 (column 0 is the left edge)
    iy5 = int((5.25 + G.Y_HALF) / G.RES)
    assert geo["col"][ix, iy5] == int(np.floor(112 - np.degrees(np.arctan2(5.25, 10.25)) / (100.0 / 224)))
    assert geo["col"][ix, iy5] < geo["col"][ix, iy0]           # left means a smaller column
    assert not geo["inside"][int(0.25 / G.RES), int((20.25 + G.Y_HALF) / G.RES)]    # 20 m to the left at 0.25 m ahead: outside the +-50 deg sector


def test_drive_slices_and_contiguity():
    ids = [f"boreas-2021-04-08-12-44-000_{i}" for i in range(3)] + [f"boreas-2021-05-06-13-19-000_{i}" for i in range(2)]
    assert G.drive_of(ids[0]) == "boreas-2021-04-08-12-44" and G.drive_slices(ids) == [(0, 3), (3, 5)]
    import pytest
    with pytest.raises(ValueError):
        G.drive_slices(ids[:3] + ids[3:] + ids[:1])


def test_prep_boreas_false_alarm_curve(tmp_path):
    H, W = 128, 224
    lab = np.zeros((2, H, W), np.uint8); lab[:, :10, :10] = 1                 # a few occupied cells; the rest is free
    lg = np.full((2, H, W), -3.0, np.float32); lg[1, 50:, :] = 2.0           # frame 1: 60% of the grid scores above 0
    run = tmp_path / "r"; run.mkdir()
    np.save(run / "val_logits.npy", lg); np.save(run / "val_labels.npy", lab)
    open(run / "frame_ids_val.txt", "w").write("boreas-2021-04-08-12-44-000_1\nboreas-2021-04-08-12-44-000_2\n")
    P = G.prep_boreas(str(run))
    k0 = int(np.searchsorted(G.FINE, 0.0))
    fa = P["cur"]["fa_roi"]
    assert fa[0, k0] == 0.0                                                    # all free scores are -3: none above 0
    assert abs(fa[1, k0] - 78 * 224 / (H * W - 100)) < 1e-9                    # rows 50 and up (78 rows) score 2.0; 100 cells are occupied
    assert P["slices"] == [(0, 2)]
