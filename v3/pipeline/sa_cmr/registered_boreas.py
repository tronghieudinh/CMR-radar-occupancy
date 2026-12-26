"""Registered evaluation on Boreas, offline part (TN3 with drives as units): leave-one-drive-out calibration on 24 clear drives.

Purpose : for every network that left drive j out (10 drives x 5 seeds) calibrate the threshold on the clear drives the network has not
          trained on (units = drives) and measure the realised loss and PFA on drive j. Boreas has no vehicle branch, so only the
          safe loss is used. The proposed rule is compared with fixed logit 0 and with CRC on frames and on 40-frame blocks.
Units   : primary pool = the 9 other original drives (held-out blocks in the net's validation part) + the 15 clear extra drives
          (exports of the net on the extra drives); sensitivity pool = the same without the five drives with remnant snow.
          Pools and drive lists come from v3/plan/config_prereg.yaml (boreas.extra_drives).
Cost    : every frame costs a loss curve, so calibration frames are taken with a fixed stride (registered, default 4); drive j is
          evaluated on all its frames.
Guard   : refuses to run without the freeze tag (registered_radial.check_freeze), writes new time-stamped files only.
Input   : data_boreas_lodo/<j>/runs/seed<s> (val and test parts), logits_boreas_lodo_new_20261224/<j>/b<k>/<drive>/seed<s>/test_*.
Output  : boreas_rows_*.csv and boreas_summary_*.csv in --out (one row per net, pool, alpha, rule; summary over drives and seeds).
Run     : python registered_boreas.py --lodo_root R --new_root N --out DIR --freeze_tag TAG [--stride 4] [--jobs 18]
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

import g3_boreas as G
import registered_radial as RR
import sa_cmr_core as C   # noqa: E402  (path set by g3_boreas)

BLOCK = G.BLOCK


def load_curves(folder, part, stride=1, offset=0):
    """Loss curves, false-alarm curves, validity and ids of every `stride`-th frame (from `offset`) of one stored part."""
    lg = np.load(f"{folder}/{part}_logits.npy", mmap_mode="r"); lb = np.load(f"{folder}/{part}_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{folder}/frame_ids_{part}.txt") if l.strip()]
    idx = np.arange(offset, len(ids), stride)
    loss, fa, valid = np.zeros((len(idx), G.KF + 2)), np.zeros((len(idx), G.KF + 2)), np.zeros(len(idx), bool)
    feats, ratio = np.zeros((len(idx), 4)), np.zeros(len(idx))
    for r, i in enumerate(idx):
        loss[r], fa[r], feats[r], ratio[r], valid[r] = G.frame_arrays(np.asarray(lg[i], np.float64), np.asarray(lb[i]))
    return dict(ids=[ids[i] for i in idx], loss=loss, fa=fa, feats=feats, ratio=ratio, valid=valid)


def by_drive(S):
    """{drive: row indices} of a stream, in order of first appearance."""
    out = {}
    for i, f in enumerate(S["ids"]):
        out.setdefault(G.drive_of(f), []).append(i)
    return {d: np.array(v) for d, v in out.items()}


def pools(config_path, original_drives, held_out):
    """{'primary_25', 'sensitivity_20', 'unseen_15'} -> calibration drives for the network that left `held_out` out:
    the other original drives plus the clear extra drives (minus the remnant-snow drives for the sensitivity pool).
    'unseen_15' holds only the extra drives, which the network never saw in training, like the held-out drive itself; the
    original drives of the other pools were in the network's training part (other blocks), so they may be easier."""
    ex = yaml.safe_load(open(config_path))["boreas"]["extra_drives"]
    add = [f"boreas-{d}" for d in ex["nominal_pool_add"]]
    remnant = {f"boreas-{d}" for d in ex["remnant_snow_5"]}
    others = [d for d in original_drives if d != held_out]
    return {"primary_25": others + add, "sensitivity_20": others + [d for d in add if d not in remnant],
            "unseen_15": list(add)}


def calibration_data(lodo_run, new_runs, stride):
    """Per-drive loss curves of the calibration drives: original drives from the validation part of the LODO run,
    extra drives from `new_runs` = {drive: folder with the net's test part for that drive}."""
    S = load_curves(lodo_run, "val", stride)
    data = {d: dict(loss=S["loss"][i], fa=S["fa"][i], valid=S["valid"][i]) for d, i in by_drive(S).items()}
    for d, folder in new_runs.items():
        T = load_curves(folder, "test", stride)
        data[d] = dict(loss=T["loss"], fa=T["fa"], valid=T["valid"])
    return data


def rules(cal, drives, alphas, block=BLOCK):
    """Thresholds (grid index, feasible, n_units) of every rule from the loss curves of the calibration `drives`:
    crc_drive (the proposed unit), crc_frame, crc_block40, and the fixed logit 0. `block` is the block length in the frames
    kept after striding (40 original frames = 40 // stride kept ones)."""
    k0 = int(np.searchsorted(G.GRID, 0.0))
    frames = np.concatenate([cal[d]["loss"][:, :G.KF + 1] for d in drives])
    blocks = np.stack([cal[d]["loss"][a:a + block, :G.KF + 1].mean(0) for d in drives
                       for a in range(0, len(cal[d]["loss"]) - block + 1, block)] or [np.zeros(G.KF + 1)])
    units = np.stack([cal[d]["loss"][:, :G.KF + 1].mean(0) for d in drives])
    out = {}
    for al in alphas:
        for name, U in (("crc_drive", units), ("crc_frame", frames), ("crc_block40", blocks)):
            g = C.crc_select_threshold(U, G.GRID, al)
            out[(name, al)] = (G.idx_of_gamma(g), bool(np.isfinite(g)), len(U))
        out[("fixed_logit0", al)] = (k0, True, 0)
    return out


def evaluate(S, k, alpha):
    """Realised loss over alpha, PFA and degradation rate of threshold index k on the evaluation stream."""
    return dict(loss_ratio=float(S["loss"][:, k].mean() / alpha), pfa=float(S["fa"][:, k].mean()),
                deg_rate=float(k == 0), n_frames=len(S["ids"]))


def net_rows(held_out, seed, lodo_root, new_root, config_path, alphas, stride):
    lodo_run = f"{lodo_root}/{held_out}/runs/seed{seed}"
    originals = sorted(os.path.basename(d) for d in glob.glob(f"{lodo_root}/boreas-*"))
    ev = load_curves(lodo_run, "test", 1)
    pl = pools(config_path, originals, held_out)
    new = {}
    for d in pl["primary_25"]:
        hits = glob.glob(f"{new_root}/{held_out}/b*/{d}/seed{seed}")
        if hits:
            new[d] = hits[0]
    cal = calibration_data(lodo_run, new, stride)
    rows = []
    for pool, drives in pl.items():
        have = [d for d in drives if d in cal]
        for (rule, al), (k, ok, n) in rules(cal, have, alphas, max(1, BLOCK // stride)).items():
            rows.append(dict(held_out=held_out, seed=seed, pool=pool, tier="record" if rule == "crc_drive" else rule, alpha=al,
                             variant=rule, n_units=n, feasible=int(ok), k=k, **evaluate(ev, k, al)))
    return rows


def work(args):
    t0 = time.time()
    rows = net_rows(*args)
    print(f"{args[0]} seed {args[1]}: {time.time() - t0:.0f} s", flush=True)
    return rows


def summarise(rows):
    g = {}
    for r in rows:
        g.setdefault((r["pool"], r["variant"], r["alpha"]), []).append(r)
    out = []
    for (pool, v, al), rs in sorted(g.items()):
        out.append(dict(pool=pool, variant=v, alpha=al, nets=len(rs), n_units=float(np.mean([r["n_units"] for r in rs])),
                        feasible_rate=float(np.mean([r["feasible"] for r in rs])),
                        loss_ratio=float(np.mean([r["loss_ratio"] for r in rs])), pfa=float(np.mean([r["pfa"] for r in rs])),
                        violation=float(np.mean([r["loss_ratio"] > 1 + 1e-12 for r in rs])), deg_rate=float(np.mean([r["deg_rate"] for r in rs]))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lodo_root", required=True); ap.add_argument("--new_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freeze_tag", required=True); ap.add_argument("--stride", type=int, default=4); ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    cfg = os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")
    alphas = yaml.safe_load(open(cfg))["boreas"]["alpha_safe_abs"]
    drives = sorted(os.path.basename(d) for d in glob.glob(f"{a.lodo_root}/boreas-*"))
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(d, s, a.lodo_root, a.new_root, cfg, alphas, a.stride) for d in drives for s in a.seeds]))
    rows = [r for rr in res for r in rr]
    RR.write_new(f"{a.out}/boreas_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/boreas_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
