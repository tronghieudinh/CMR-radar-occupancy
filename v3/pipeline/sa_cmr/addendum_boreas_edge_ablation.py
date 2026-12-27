"""Front-edge term on Boreas (addendum B28): mu = 0.5 (registered) against mu = 0, with the uniform cell loss as a yardstick.

Purpose : on RADIal the effect of the edge term is tied to the annotation convention of the camera blind zone. Boreas labels come from
          lidar and no blind zone is labeled occupied, so the edge term can be measured there. Each variant calibrates its own loss with
          the drive rule (primary_25 pool, leave one drive out) and is evaluated on the held-out drive in four quantities: its own
          loss over alpha, the loss of the registered variant over alpha at the same threshold, the uniform cell loss over alpha (the
          conventional miss rate of the occupied cells in the ROI) at the same threshold, and PFA.
Variants: centre (r0 25 m, mu 0.5, registered), mu0 (r0 25 m, mu 0: range weights only), uniform (r0 infinite, mu 0: uniform cell loss).
Identity: the centre variant must equal the registered crc_drive rows of primary_25 (loss_ratio and pfa, 1e-9) for every network.
Input   : --lodo_root, --new_root, --registered_rows, --freeze_tag, --out; optional --alpha (0.08), --seeds, --held_out, --stride.
Output  : edge_rows_<ts>.csv (one row per network and variant) and edge_summary_<ts>.csv (mean over networks) in --out.
Run     : python addendum_boreas_edge_ablation.py --lodo_root R --new_root N --registered_rows CSV --out DIR --freeze_tag TAG
"""
import argparse
import csv
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import addendum_boreas_cluster_ablation as CA
import g3_boreas as G
import registered_boreas as RB
import registered_radial as RR
import sa_cmr_core as C

MU = {"centre": 0.5, "mu0": 0.0, "uniform": 0.0}          # edge weight of each variant
R0 = {"centre": 25.0, "mu0": 25.0, "uniform": 1e12}       # range scale (1e12: all weights equal)


def weights_of(name):
    """Weight parameters of a variant: the registered ones of g3_boreas with the variant's mu and r0."""
    return dict(G.WEIGHTS, mu=MU[name], r0=R0[name])


def frame_curves(s, y, names):
    """Safe-loss curves of one frame for each variant (columns as in g3_boreas.frame_arrays), the false-alarm curve, and validity."""
    loss = {}
    ok = False
    for n in names:
        w, ok = C.compute_beta_safe_weights(y, G.ROW_RANGE, **weights_of(n))
        curve = np.zeros(G.KF + 2)
        curve[:G.KF + 1] = C.frame_safe_loss_curve(s, w, G.GRID)
        curve[G.INF_COL] = 1.0 if ok else 0.0
        loss[n] = curve
    sf = np.sort(s[y == 0])
    fa = np.zeros(G.KF + 2)
    fa[:G.KF + 1] = 1 - np.searchsorted(sf, G.GRID, "left") / sf.size if sf.size else 0.0
    return loss, fa, ok


def load_multi(folder, part, stride, names):
    """Like registered_boreas.load_curves, with one loss-curve matrix per variant in `names`."""
    lg = np.load(f"{folder}/{part}_logits.npy", mmap_mode="r"); lb = np.load(f"{folder}/{part}_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{folder}/frame_ids_{part}.txt") if l.strip()]
    idx = np.arange(0, len(ids), stride)
    loss = {n: np.zeros((len(idx), G.KF + 2)) for n in names}
    fa, valid = np.zeros((len(idx), G.KF + 2)), np.zeros(len(idx), bool)
    for r, i in enumerate(idx):
        lo, fa[r], valid[r] = frame_curves(np.asarray(lg[i], np.float64), np.asarray(lb[i]), names)
        for n in names:
            loss[n][r] = lo[n]
    return dict(ids=[ids[i] for i in idx], loss=loss, fa=fa, valid=valid)


def net_rows(held_out, seed, lodo_root, new_root, config_path, alpha, stride):
    """One row per variant for the network that left `held_out` out (pool primary_25, rule crc_drive, target alpha)."""
    names = list(MU)
    lodo_run = f"{lodo_root}/{held_out}/runs/seed{seed}"
    originals = sorted(os.path.basename(d) for d in glob.glob(f"{lodo_root}/boreas-*"))
    drives = RB.pools(config_path, originals, held_out)["primary_25"]
    ev = load_multi(lodo_run, "test", 1, names)
    S = load_multi(lodo_run, "val", stride, names)
    cal = {d: {n: S["loss"][n][i] for n in names} for d, i in RB.by_drive(S).items()}
    for d in drives:
        hits = glob.glob(f"{new_root}/{held_out}/b*/{d}/seed{seed}")
        if hits:
            T = load_multi(hits[0], "test", stride, names)
            cal[d] = {n: T["loss"][n] for n in names}
    have = [d for d in drives if d in cal]
    rows = []
    for n in names:
        units = np.stack([cal[d][n][:, :G.KF + 1].mean(0) for d in have])
        g = C.crc_select_threshold(units, G.GRID, alpha)
        k = G.idx_of_gamma(g)
        rows.append(dict(held_out=held_out, seed=seed, variant=n, mu=MU[n], alpha=alpha, n_units=len(have), feasible=int(np.isfinite(g)), k=k,
                         own_ratio=float(ev["loss"][n][:, k].mean() / alpha), centre_ratio=float(ev["loss"]["centre"][:, k].mean() / alpha),
                         uniform_ratio=float(ev["loss"]["uniform"][:, k].mean() / alpha), pfa=float(ev["fa"][:, k].mean()),
                         deg_rate=float(k == 0), n_frames=len(ev["ids"])))
    return rows


def work(args):
    t0 = time.time()
    rows = net_rows(*args)
    print(f"{args[0]} seed {args[1]}: {time.time() - t0:.0f} s", flush=True)
    return rows


def summarise(rows):
    """Mean over networks per variant, and the paired difference mu0 minus centre in PFA (positive: the edge term lowers PFA)."""
    out = []
    for n in MU:
        rs = [r for r in rows if r["variant"] == n]
        out.append(dict(variant=n, mu=MU[n], alpha=rs[0]["alpha"], nets=len(rs), feasible_rate=float(np.mean([r["feasible"] for r in rs])),
                        own_ratio=float(np.mean([r["own_ratio"] for r in rs])), own_max=float(np.max([r["own_ratio"] for r in rs])),
                        centre_ratio=float(np.mean([r["centre_ratio"] for r in rs])), uniform_ratio=float(np.mean([r["uniform_ratio"] for r in rs])),
                        pfa=float(np.mean([r["pfa"] for r in rs])), own_violation=float(np.mean([r["own_ratio"] > 1 + 1e-12 for r in rs]))))
    by = {(r["held_out"], r["seed"], r["variant"]): r for r in rows}
    d = [by[(h, s, "mu0")]["pfa"] - by[(h, s, "centre")]["pfa"] for (h, s, v) in by if v == "centre"]
    out.append(dict(variant="mu0_minus_centre_pfa", mu="", alpha=rows[0]["alpha"], nets=len(d), pfa=float(np.mean(d)), own_ratio=float(np.max(d))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lodo_root", required=True); ap.add_argument("--new_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--registered_rows", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--stride", type=int, default=4); ap.add_argument("--jobs", type=int, default=18); ap.add_argument("--alpha", type=float, default=0.08)
    ap.add_argument("--held_out", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    cfg = os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")
    drives = a.held_out or sorted(os.path.basename(d) for d in glob.glob(f"{a.lodo_root}/boreas-*"))
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(d, s, a.lodo_root, a.new_root, cfg, a.alpha, a.stride) for d in drives for s in a.seeds]))
    rows = [r for rr in res for r in rr]
    print("identity check passed for", CA.check_identity(rows, list(csv.DictReader(open(a.registered_rows)))), "centre rows", flush=True)
    RR.write_new(f"{a.out}/edge_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/edge_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
