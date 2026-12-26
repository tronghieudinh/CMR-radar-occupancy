"""Known-answer tests for the registered RADIal driver (calibrate on val, evaluate on the segmented test part)."""
import os
import subprocess

import numpy as np
import pytest

import registered_radial as R
import tn1_tn2_radial_val as T
from tests.test_tn1_tn2 import make_run


def add_test_part(tmp_path, run, lab_csv):
    """Four test recordings, each cut into two segments that are not adjacent: order A1 B1 A2 B2 C1 D1 C2 D2 (10 frames each)."""
    rg = np.random.default_rng(7)
    order = [("T0", 0), ("T1", 0), ("T0", 1), ("T1", 1), ("T2", 0), ("T3", 0), ("T2", 1), ("T3", 1)]
    ids = [f"RECORD@2021-01-01_00.00.0{n[-1]}_{s * 10 + i:06d}" for n, s in order for i in range(10)]
    N = len(ids)
    lab = np.zeros((N, T.ROWS, T.COLS), np.uint8)
    for k in range(N):
        r0 = int(rg.integers(10, 100)); c0 = int(rg.integers(20, 190))
        lab[k, r0:r0 + 4, c0:c0 + 6] = 1
    lg = (1.5 * lab + rg.normal(size=lab.shape)).astype(np.float32)
    np.save(os.path.join(run, "test_logits.npy"), lg); np.save(os.path.join(run, "test_labels.npy"), lab)
    open(os.path.join(run, "frame_ids_test.txt"), "w").write("\n".join(ids))
    rows = []
    for k in range(0, N, 3):
        r, c = np.argwhere(lab[k] > 0)[0]
        R_m = (r + 0.5) * T.M_PER_ROW; A = -(c + 0.5 - 112) * 0.4
        rows.append(f"{int(ids[k].rsplit('_', 1)[1])},{R_m},{A},{ids[k].rsplit('_', 1)[0]},0.0")
    with open(lab_csv, "a") as fh:
        fh.write("\n" + "\n".join(rows))
    return ids, lg, lab


def test_segments_and_groups_of_a_cut_recording():
    ids = ["RECORD@2021-01-01_00.00.00_000000"] * 2 + ["RECORD@2021-01-01_00.00.01_000000"] + ["RECORD@2021-01-01_00.00.00_000001"]
    assert T.rec_segments(ids) == [(0, 2), (2, 3), (3, 4)]
    assert T.rec_groups(ids) == [[(0, 2), (3, 4)], [(2, 3)]]
    with pytest.raises(ValueError):
        T.rec_slices(ids)                                                # the validation rule still demands contiguity


def test_registered_pipeline_matches_a_direct_computation(tmp_path):
    run, lab_csv = make_run(tmp_path)
    ids_t, lg_t, lab_t = add_test_part(tmp_path, run, lab_csv)
    alphas = {"record": [0.3], "sub15": [0.3], "sub10": [0.3]}
    rows, g12 = R.evaluate_run(run, T.read_vehicles(lab_csv), alphas, [0.3])
    r = next(x for x in rows if x["variant"] == "V1" and x["tier"] == "record")
    # direct: threshold from the validation recordings, realised P_M and P_FA on the test frames
    Pv = T.prep_run(run, T.read_vehicles(lab_csv))
    units = T.make_units(Pv["slices"], "record")
    k = T.gamma_index(R.T.C.crc_select_threshold(np.stack([Pv["cur"]["V1"][a:b].mean(0) for a, b in units]), T.GRID, 0.3))
    assert r["k"] == k and r["n_units"] == 6 and r["split"] == 0
    roi = (T.RANGE_M <= T.ROI_M)[:, None]
    pm, pfa = [], []
    for i in range(len(ids_t)):
        occ, free = (lab_t[i] > 0) & roi, (lab_t[i] == 0) & roi
        pm.append(np.mean(lg_t[i][occ] < T.GRID[k])); pfa.append(np.mean(lg_t[i][free] >= T.GRID[k]))
    assert abs(r["pm_roi"] - np.mean(pm)) < 1e-9 and abs(r["pfa_roi"] - np.mean(pfa)) < 1e-9
    assert {x["variant"] for x in g12} >= {"fixed_uncal", "plugin", "crc_frame", "ltt_frame"}


def test_unit_vehicle_miss_joins_the_segments_of_a_recording(tmp_path):
    run, lab_csv = make_run(tmp_path)
    ids_t, _, _ = add_test_part(tmp_path, run, lab_csv)
    Pt = T.prep_run(run, T.read_vehicles(lab_csv), part="test")
    assert len(Pt["slices"]) == 8 and len(Pt["groups"]) == 4              # 8 segments, 4 recordings
    P = R.concat_parts(T.prep_run(run, T.read_vehicles(lab_csv)), Pt)
    nv = len(T.prep_run(run, T.read_vehicles(lab_csv))["ids"])
    assert P["test_units"][0] == [(nv + 0, nv + 10), (nv + 20, nv + 30)] and P["v_frame"].max() < len(P["ids"])
    k = 100
    fe = np.concatenate([T.unit_frames(u) for u in P["test_units"]])
    m = T.eval_metrics(P, fe, P["test_units"], k, "V1")
    per = []
    for u in P["test_units"]:
        sel = T.unit_mask(P["v_frame"], u)
        if sel.any():
            per.append(np.mean(P["v_score"][sel] < T.GRID[k]))
    assert abs(m["veh_miss_unit"] - np.mean(per)) < 1e-12


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True)


def test_freeze_guard(tmp_path):
    git(tmp_path, "init", "-q"); git(tmp_path, "config", "user.email", "a@b"); git(tmp_path, "config", "user.name", "t")
    (tmp_path / "f.txt").write_text("one")
    git(tmp_path, "add", "f.txt"); git(tmp_path, "commit", "-q", "-m", "x")
    with pytest.raises(SystemExit, match="does not exist"):
        R.check_freeze("v3-freeze", ["f.txt"], str(tmp_path))
    git(tmp_path, "tag", "v3-freeze")
    R.check_freeze("v3-freeze", ["f.txt"], str(tmp_path))                  # unchanged: passes
    (tmp_path / "f.txt").write_text("two")
    with pytest.raises(SystemExit, match="changed since"):
        R.check_freeze("v3-freeze", ["f.txt"], str(tmp_path))


def test_registered_targets_follow_the_config_and_results_are_never_overwritten(tmp_path):
    cfg = os.path.join(os.path.dirname(__file__), "..", "..", "..", "plan", "config_prereg.yaml")
    alphas, av = R.load_targets(cfg)
    assert alphas["record"] == [0.06, 0.08, 0.10] and alphas["sub15"] == [0.03, 0.04] and alphas["sub10"] == [0.02, 0.03, 0.04] and av == [0.10, 0.15, 0.20]
    f = tmp_path / "x.csv"; f.write_text("a\n1\n")
    with pytest.raises(SystemExit):
        R.write_new(str(f), [{"a": 1}])


def _direct_pm_pfa(fn, lg, lab, k):
    roi = (T.RANGE_M <= T.ROI_M)[:, None]
    pm, pfa = [], []
    for i in range(len(lg)):
        s = fn(np.asarray(lg[i], np.float64))
        occ, free = (lab[i] > 0) & roi, (lab[i] == 0) & roi
        pm.append(np.mean(s[occ] < T.GRID[k])); pfa.append(np.mean(s[free] >= T.GRID[k]))
    return float(np.mean(pm)), float(np.mean(pfa))


def test_scored_rules_apply_the_val_fitted_map_to_test(tmp_path):
    import baseline_lts as L
    import baseline_os_cfar as O
    run, lab_csv = make_run(tmp_path, recs=6, per=20)
    ids_t, lg_t, lab_t = add_test_part(tmp_path, run, lab_csv)
    alphas = {"record": [0.3], "sub15": [0.3], "sub10": [0.3]}
    os_rows, lts_rows = R.evaluate_scored(run, T.read_vehicles(lab_csv), alphas, with_lts=False)
    assert set(os_rows) == {"os_cfar_logit"} and set(lts_rows) == {"temp_range_crc"}
    r = next(x for x in os_rows["os_cfar_logit"] if x["tier"] == "record")
    pm, pfa = _direct_pm_pfa(O.os_cfar_scores, lg_t, lab_t, r["k"])
    assert abs(r["pm_roi"] - pm) < 1e-9 and abs(r["pfa_roi"] - pfa) < 1e-9 and r["n_units"] == 6
    # temperature by band: refit on all validation frames exactly as the driver does and apply to the test frames
    z, y = np.load(f"{run}/val_logits.npy"), np.load(f"{run}/val_labels.npy")
    fn = L.temp_range_fn(z, y)
    r2 = next(x for x in lts_rows["temp_range_crc"] if x["tier"] == "record")
    pm2, pfa2 = _direct_pm_pfa(fn, lg_t, lab_t, r2["k"])
    assert abs(r2["pm_roi"] - pm2) < 1e-9 and abs(r2["pfa_roi"] - pfa2) < 1e-9


def test_lts_rule_with_the_same_seed_is_reproducible(tmp_path):
    pytest.importorskip("torch")
    run, lab_csv = make_run(tmp_path, recs=6, per=20)
    add_test_part(tmp_path, run, lab_csv)
    alphas = {"record": [0.3], "sub15": [0.3], "sub10": [0.3]}
    a = R.evaluate_scored(run, T.read_vehicles(lab_csv), alphas, lts_epochs=1, lts_seed=3)[1]["lts_crc"]
    b = R.evaluate_scored(run, T.read_vehicles(lab_csv), alphas, lts_epochs=1, lts_seed=3)[1]["lts_crc"]
    assert [(x["tier"], x["k"], round(x["pm_roi"], 12)) for x in a] == [(x["tier"], x["k"], round(x["pm_roi"], 12)) for x in b]
    assert len(a) >= 2
