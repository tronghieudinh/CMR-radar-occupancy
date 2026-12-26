"""Known-answer tests for the TN1/TN2 driver on a small synthetic run folder."""
import numpy as np

import tn1_tn2_radial_val as T


def make_run(tmp_path, recs=6, per=20, seed=0):
    rg = np.random.default_rng(seed)
    N = recs * per
    ids = [f"RECORD@2020-01-01_00.00.0{r}_{i:06d}" for r in range(recs) for i in range(per)]
    lab = np.zeros((N, T.ROWS, T.COLS), np.uint8)
    for k in range(N):
        r0 = int(rg.integers(10, 100)); c0 = int(rg.integers(20, 190))
        lab[k, r0:r0 + 4, c0:c0 + 6] = 1
    lg = (2.0 * lab + rg.normal(size=lab.shape)).astype(np.float32)
    d = tmp_path / "run"; d.mkdir()
    np.save(d / "val_logits.npy", lg); np.save(d / "val_labels.npy", lab)
    open(d / "frame_ids_val.txt", "w").write("\n".join(ids))
    rows = ["numSample,radar_R_m,radar_A_deg,dataset,Difficult"]
    for k in range(0, N, 3):
        r, c = np.argwhere(lab[k] > 0)[0]
        R = (r + 0.5) * T.M_PER_ROW; A = -(c + 0.5 - 112) * 0.4
        rows.append(f"{int(ids[k].rsplit('_', 1)[1])},{R},{A},{ids[k].rsplit('_', 1)[0]},0.0")
    open(tmp_path / "labels.csv", "w").write("\n".join(rows))
    return str(d), str(tmp_path / "labels.csv")


def test_vehicle_point_to_cell(tmp_path):
    (tmp_path / "l.csv").write_text("numSample,radar_R_m,radar_A_deg,dataset,Difficult\n"
                                    "5,10.0,-8.0,RECORD@x,0.0\n6,-1,0,RECORD@x,0.0\n7,60.0,0,RECORD@x,0.0\n")
    v = T.read_vehicles(str(tmp_path / "l.csv"))
    assert v == {"RECORD@x_000005": [(24, 132)]}      # row floor(10/0.4023)=24, col floor(112 + 8/0.4)=132; no-radar and >50 m dropped


def test_frame_stats_match_brute_force():
    rg = np.random.default_rng(1)
    s = rg.normal(size=(T.ROWS, T.COLS)); y = (rg.random((T.ROWS, T.COLS)) < 0.05).astype(np.uint8)
    g = np.array([-np.inf, -0.5, 0.0, 0.7, np.inf])
    st = T.frame_stats(s, y, T.frame_weights(y), g)
    roi = (T.RANGE_M <= T.ROI_M)[:, None]
    occ, free = (y > 0) & roi, (y == 0) & roi
    for i, x in enumerate(g):
        assert abs(st["miss_roi"][i] - (s[occ] < x).mean()) < 1e-12
        assert abs(st["fa_roi"][i] - (s[free] >= x).mean()) < 1e-12
    assert st["miss_roi"][0] == 0 and st["fa_roi"][0] == 1 and st["V1"][0] == 0


def test_invariance_valid_maps_exact_and_negative_control_breaks(tmp_path):
    run, _ = make_run(tmp_path, recs=4, per=10)
    rows = T.invariance_rows(run, alphas=(("record", 0.3),))
    good = [r for r in rows if "NEGATIVE" not in r["transform"]]
    ctrl = [r for r in rows if "NEGATIVE" in r["transform"]]
    assert all(r["mask_cells_differ"] == 0 and r["abs_threshold_diff"] < 1e-9 and r["max_unit_loss_diff"] < 1e-12 for r in good)
    assert any(r["mask_cells_differ"] > 0 or r["max_unit_loss_diff"] > 0 for r in ctrl)


def test_cv_rows_deterministic_checks_and_infeasible_case(tmp_path):
    run, lab = make_run(tmp_path)
    P = T.prep_run(run, T.read_vehicles(lab))
    assert len(P["slices"]) == 6 and len(P["v_frame"]) > 0
    alphas = {"record": [0.3, 0.05], "sub15": [0.3], "sub10": [0.3]}
    rows = T.cv_rows(P, "r", 4, alphas, [0.4], seed=7, n_cal=4)
    rows2 = T.cv_rows(P, "r", 4, alphas, [0.4], seed=7, n_cal=4)
    assert [r["k"] for r in rows] == [r["k"] for r in rows2]                    # reproducible
    inf = [r for r in rows if r["tier"] == "record" and r["alpha"] == 0.05]     # 4 units: alpha < 1/5 -> infeasible
    assert inf and all(r["feasible"] == 0 and r["pm_roi"] == 0 and abs(r["pfa_roi"] - 1) < 1e-12 for r in inf if r["variant"] != "V4")
    summ, bad = T.summarise(rows)
    assert bad == 0 and summ                                                     # P2.1: V4 never above V3a in P_FA reduction / vehicle miss
    v4 = [r for r in rows if r["variant"] == "V4" and r["feasible"]]
    for r in v4:
        r3 = next(x for x in rows if (x["split"], x["tier"], x["alpha"], x["variant"]) == (r["split"], r["tier"], r["alpha"], "V3a"))
        assert r["pfa_roi"] >= r3["pfa_roi"] - 1e-12


def test_write_csv_accepts_rows_with_different_fields(tmp_path):
    p = str(tmp_path / "x.csv")
    T.write_csv(p, [dict(a=1), dict(a=2, b=3)])
    assert open(p).read().splitlines() == ["a,b", "1,", "2,3"]


def test_sensitivity_variants_change_only_the_named_parameter_and_cmin_acts():
    base = T.SENS_VARIANTS["V3a"]
    for name, p in T.SENS_VARIANTS.items():
        if name == "V3a":
            continue
        diff = {k for k in p if p[k] != base.get(k)}
        assert len(diff) == 1 and diff <= {"r0", "mu", "beta", "c_min"}, name
    y = np.zeros((T.ROWS, T.COLS), np.uint8)
    y[30:34, 50:56] = 1                  # a 24-cell block
    y[60, 100] = 1                       # a single-cell cluster
    try:
        T.use_variants("sens")
        w = T.frame_weights(y)
    finally:
        T.use_variants("main")
    assert set(T.VARIANTS) == set(T.MAIN_VARIANTS) and "s_cmin_1" in w
    # a one-cell cluster has no edge term for c_min 2 or 4 (only the regional term), and gains one for c_min 1
    assert w["s_cmin_1"][60, 100] > w["V3a"][60, 100] > 0 and w["s_cmin_4"][60, 100] == w["V3a"][60, 100]
    # the 24-cell block keeps its edge cells for every c_min tested
    assert w["s_cmin_4"][30, 50] == w["V3a"][30, 50]

def test_use_variants_roundtrip():
    T.use_variants("sens"); assert "s_beta_0" in T.VARIANTS
    T.use_variants("main"); assert "s_beta_0" not in T.VARIANTS and "V0" in T.VARIANTS


def test_beta_changes_weights_only_when_clusters_differ_in_size():
    y = np.zeros((T.ROWS, T.COLS), np.uint8)
    y[30:34, 50:62] = 1                  # a large block: its first two rows along each ray are the edge cells
    y[60:62, 100:103] = 1                # a small block, apart from the first
    one = np.zeros_like(y); one[30:34, 50:62] = 1
    try:
        T.use_variants("sens")
        w2, w1 = T.frame_weights(y), T.frame_weights(one)
    finally:
        T.use_variants("main")
    ratio = lambda w, a, b: w[a] / w[b]
    # two clusters of different size: beta 0 and 1 weigh a small-cluster cell differently from a large-cluster cell
    assert abs(ratio(w2["s_beta_0"], (60, 100), (30, 50)) - ratio(w2["s_beta_1"], (60, 100), (30, 50))) > 1e-3
    # a single cluster: the factor |C|^-beta is the same for every edge cell and cancels in the normalisation
    assert np.allclose(w1["s_beta_0"], w1["s_beta_1"])
