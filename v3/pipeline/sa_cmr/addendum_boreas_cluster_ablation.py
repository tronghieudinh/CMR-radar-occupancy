"""Cluster-weight ablation of the safe loss on Boreas (addendum B15): kappa and c_min around the registered centre (0.5, 2).

Purpose : measure on Boreas, where lidar labels give many clusters per frame, what the cluster exponent kappa and the minimum cluster
          size c_min change. Each variant calibrates its own safe loss with the drive rule (primary_25 pool, leave one drive out) and is
          evaluated on the held-out drive in three quantities: its own loss over alpha, PFA, and the loss of the centre variant over
          alpha at the same threshold (a common yardstick, since the losses of different variants cannot be compared directly).
Identity: the centre variant must equal the registered crc_drive rows of primary_25 (loss_ratio and pfa, 1e-9) for every network
          of this run; otherwise the run stops.
Input   : --lodo_root, --new_root (as registered_boreas.py), --registered_rows, --freeze_tag, --out; optional --alpha (default
          0.08), --only (variant names to run, the centre is always added), --seeds, --held_out (subset of drives, for a timing pilot).
Output  : cluster_rows_<ts>.csv (one row per network and variant) and cluster_summary_<ts>.csv (mean over networks) in --out.
Run     : python addendum_boreas_cluster_ablation.py --lodo_root R --new_root N --registered_rows CSV --out DIR --freeze_tag TAG
"""
import argparse
import csv
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import g3_boreas as G
import registered_boreas as RB
import registered_radial as RR
import sa_cmr_core as C

TOL = 1e-9
VARIANTS = {"centre": (0.5, 2), "kappa0": (0.0, 2), "kappa1": (1.0, 2), "cmin1": (0.5, 1), "cmin4": (0.5, 4)}   # name -> (kappa, c_min)


def weights_of(name):
    """Weight parameters of a variant: the registered ones of g3_boreas with the variant's kappa (called beta in the core) and c_min."""
    kappa, c_min = VARIANTS[name]
    return dict(G.WEIGHTS, beta=kappa, c_min=c_min)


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


def net_rows(held_out, seed, lodo_root, new_root, config_path, alpha, stride, names):
    """One row per variant for the network that left `held_out` out (pool primary_25, rule crc_drive, target alpha)."""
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
        rows.append(dict(held_out=held_out, seed=seed, variant=n, kappa=VARIANTS[n][0], c_min=VARIANTS[n][1], alpha=alpha, n_units=len(have),
                         feasible=int(np.isfinite(g)), k=k, own_ratio=float(ev["loss"][n][:, k].mean() / alpha),
                         ref_ratio=float(ev["loss"]["centre"][:, k].mean() / alpha), pfa=float(ev["fa"][:, k].mean()),
                         deg_rate=float(k == 0), n_frames=len(ev["ids"])))
    return rows


def work(args):
    t0 = time.time()
    rows = net_rows(*args)
    print(f"{args[0]} seed {args[1]}: {time.time() - t0:.0f} s", flush=True)
    return rows


def check_identity(rows, registered):
    """The centre rows must equal the registered primary_25 crc_drive rows at this alpha; returns the number of rows compared."""
    ref = {(r["held_out"], int(r["seed"]), round(float(r["alpha"]), 6)): r for r in registered if r["pool"] == "primary_25" and r["variant"] == "crc_drive"}
    n = 0
    for r in rows:
        if r["variant"] != "centre":
            continue
        key = (r["held_out"], int(r["seed"]), round(float(r["alpha"]), 6))
        if key not in ref:
            raise SystemExit(f"identity check: no registered row for {key}")
        for mine, theirs in (("own_ratio", "loss_ratio"), ("pfa", "pfa")):
            if abs(float(ref[key][theirs]) - float(r[mine])) > TOL:
                raise SystemExit(f"identity check failed for {key}, {mine}: {ref[key][theirs]} against {r[mine]}")
        n += 1
    if n == 0:
        raise SystemExit("identity check: no centre rows to compare")
    return n


def summarise(rows):
    """Mean over networks per variant: own loss/alpha, centre loss/alpha at the same threshold, PFA, share of networks above 1."""
    out = []
    for n in dict.fromkeys(r["variant"] for r in rows):
        rs = [r for r in rows if r["variant"] == n]
        out.append(dict(variant=n, kappa=rs[0]["kappa"], c_min=rs[0]["c_min"], alpha=rs[0]["alpha"], nets=len(rs),
                        feasible_rate=float(np.mean([r["feasible"] for r in rs])), own_ratio=float(np.mean([r["own_ratio"] for r in rs])),
                        own_max=float(np.max([r["own_ratio"] for r in rs])), ref_ratio=float(np.mean([r["ref_ratio"] for r in rs])),
                        pfa=float(np.mean([r["pfa"] for r in rs])), own_violation=float(np.mean([r["own_ratio"] > 1 + 1e-12 for r in rs]))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lodo_root", required=True); ap.add_argument("--new_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--registered_rows", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--stride", type=int, default=4); ap.add_argument("--jobs", type=int, default=18); ap.add_argument("--alpha", type=float, default=0.08)
    ap.add_argument("--only", nargs="+", default=list(VARIANTS)); ap.add_argument("--held_out", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    names = list(dict.fromkeys(["centre"] + list(a.only)))
    cfg = os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")
    drives = a.held_out or sorted(os.path.basename(d) for d in glob.glob(f"{a.lodo_root}/boreas-*"))
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(d, s, a.lodo_root, a.new_root, cfg, a.alpha, a.stride, names) for d in drives for s in a.seeds]))
    rows = [r for rr in res for r in rr]
    print("identity check passed for", check_identity(rows, list(csv.DictReader(open(a.registered_rows)))), "centre rows", flush=True)
    RR.write_new(f"{a.out}/cluster_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/cluster_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
