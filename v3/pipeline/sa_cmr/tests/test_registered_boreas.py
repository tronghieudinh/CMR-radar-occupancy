"""Known-answer tests for the registered Boreas offline driver (small synthetic LODO folders)."""
import os

import numpy as np

import g3_boreas as G
import registered_boreas as RB
import sa_cmr_core as C

H, W = 128, 224
CFG = os.path.join(os.path.dirname(__file__), "..", "..", "..", "plan", "config_prereg.yaml")


def write_part(folder, part, drive, n, seed, shift=0.0):
    """n frames of `drive` with a block of occupied cells; logits = 2 * label + noise + shift."""
    rg = np.random.default_rng(seed)
    os.makedirs(folder, exist_ok=True)
    lab = np.zeros((n, H, W), np.uint8)
    for k in range(n):
        r0 = int(rg.integers(5, 90)); c0 = int(rg.integers(10, 200))
        lab[k, r0:r0 + 6, c0:c0 + 8] = 1
    lg = (2.0 * lab + rg.normal(size=lab.shape) + shift).astype(np.float32)
    np.save(f"{folder}/{part}_logits.npy", lg); np.save(f"{folder}/{part}_labels.npy", lab)
    open(f"{folder}/frame_ids_{part}.txt", "w").write("\n".join(f"{drive}-000_{k:06d}" for k in range(n)))
    return lg, lab


def test_pools_follow_the_config():
    originals = [f"boreas-2021-0{i}-01-00-00" for i in range(1, 6)]
    p = RB.pools(CFG, originals, originals[0])
    assert len(p["primary_25"]) == 4 + 15 and len(p["sensitivity_20"]) == 4 + 10
    assert p["unseen_15"] == [d for d in p["primary_25"] if d not in originals]
    assert originals[0] not in p["primary_25"] and "boreas-2021-01-15-12-17" in p["primary_25"] and "boreas-2021-01-15-12-17" not in p["sensitivity_20"]


def test_loading_uses_the_stride_and_groups_frames_by_drive(tmp_path):
    write_part(str(tmp_path / "a"), "val", "boreas-2021-04-08-12-44", 5, 0)
    S = RB.load_curves(str(tmp_path / "a"), "val", stride=2)
    assert [i.split("_")[1] for i in S["ids"]] == ["000000", "000002", "000004"] and S["loss"].shape == (3, G.KF + 2)
    assert {d: v.tolist() for d, v in RB.by_drive(S).items()} == {"boreas-2021-04-08-12-44": [0, 1, 2]}


def test_rules_and_evaluation_match_direct_computation(tmp_path):
    d1, d2, d3 = "boreas-2021-04-08-12-44", "boreas-2021-05-06-13-19", "boreas-2021-07-27-14-43"
    cal = {}
    for i, d in enumerate((d1, d2, d3)):
        write_part(str(tmp_path / d), "test", d, 4, i)
        S = RB.load_curves(str(tmp_path / d), "test", 1)
        cal[d] = dict(loss=S["loss"], fa=S["fa"], valid=S["valid"])
    alphas = [0.4]
    r = RB.rules(cal, [d1, d2, d3], alphas)
    units = np.stack([cal[d]["loss"][:, :G.KF + 1].mean(0) for d in (d1, d2, d3)])
    g = C.crc_select_threshold(units, G.GRID, 0.4)
    k, ok, n = r[("crc_drive", 0.4)]
    assert k == G.idx_of_gamma(g) and ok == bool(np.isfinite(g)) and n == 3
    assert r[("fixed_logit0", 0.4)][0] == int(np.searchsorted(G.GRID, 0.0))
    assert r[("crc_block40", 0.4)][2] == 1                                         # 4 frames per drive: no full block -> one empty unit stands in
    assert RB.rules(cal, [d1, d2, d3], alphas, block=2)[("crc_block40", 0.4)][2] == 6    # block of 2 kept frames: two blocks per 4-frame drive
    ev_lg, ev_lab = write_part(str(tmp_path / "ev"), "test", "boreas-2021-11-02-11-16", 3, 9)
    E = RB.load_curves(str(tmp_path / "ev"), "test", 1)
    res = RB.evaluate(E, k, 0.4)
    loss = []
    for i in range(3):
        w, _ = C.compute_beta_safe_weights(ev_lab[i], G.ROW_RANGE, **G.WEIGHTS)
        s = ev_lg[i].astype(np.float64)
        gam = G.GRID[k] if k <= G.KF else np.inf
        loss.append(float((w * (s < gam)).sum()))
    assert abs(res["loss_ratio"] - np.mean(loss) / 0.4) < 1e-9 and res["n_frames"] == 3


def test_net_rows_end_to_end_and_summary(tmp_path):
    lodo, new = str(tmp_path / "lodo"), str(tmp_path / "new")
    originals = ["boreas-2021-04-08-12-44", "boreas-2021-05-06-13-19", "boreas-2021-05-13-16-11"]
    for j in originals:
        run = f"{lodo}/{j}/runs/seed2026"
        write_part(run, "test", j, 3, 1)
        # val part: two other drives (their ids carry the drive)
        rg_ids, rows_lg, rows_lab = [], [], []
        for d, sd in zip([o for o in originals if o != j], (11, 12)):
            lg, lab = write_part(str(tmp_path / "tmp"), "val", d, 3, sd)
            rg_ids += [f"{d}-000_{k:06d}" for k in range(3)]; rows_lg.append(lg); rows_lab.append(lab)
        np.save(f"{run}/val_logits.npy", np.concatenate(rows_lg)); np.save(f"{run}/val_labels.npy", np.concatenate(rows_lab))
        open(f"{run}/frame_ids_val.txt", "w").write("\n".join(rg_ids))
        for k_, d in enumerate(("boreas-2021-03-02-13-38", "boreas-2021-03-23-12-43")):
            write_part(f"{new}/{j}/b1/{d}/seed2026", "test", d, 3, 20 + k_)
    rows = RB.net_rows(originals[0], 2026, lodo, new, CFG, [0.4], stride=1)
    names = {(r["pool"], r["variant"]) for r in rows}
    assert ("primary_25", "crc_drive") in names and ("sensitivity_20", "crc_frame") in names
    r = next(x for x in rows if x["pool"] == "primary_25" and x["variant"] == "crc_drive")
    assert r["n_units"] == 4 and r["held_out"] == originals[0]              # 2 other originals + 2 extra drives present in this toy export
    s = RB.summarise(rows)
    assert all(0.0 <= x["feasible_rate"] <= 1.0 for x in s) and {x["pool"] for x in s} == {"primary_25", "sensitivity_20", "unseen_15"}
