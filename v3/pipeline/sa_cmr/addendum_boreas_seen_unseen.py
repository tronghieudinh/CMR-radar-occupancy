"""Boreas calibration drives seen or unseen in training: paired comparison on identical frames (addendum B37).

Purpose : in the leave-one-drive-out protocol the network that left drive j out trained on other blocks of the other nine drives, so
          nine of the 24 calibration drives are "seen". For a drive d the validation frames of d in the network that left drive i
          (i != d) are a subset of the test frames of the network that left d out. On exactly these frames, with the same seed and
          the same threshold, the loss of the seen network is compared with that of the unseen network.
Thresholds : logit 0, and the registered thresholds of the drive rule on pool primary_25 of the unseen network at alpha 0.08, 0.12.
Identity: the mean loss over all test frames of every unseen network at its registered threshold, divided by alpha, must equal the
          registered loss_ratio (1e-9); the validation frames of d must lie in the test frames of the network that left d out.
Input   : --lodo_root, --registered_rows (boreas_rows_*.csv of the registered run), --freeze_tag, --out.
Output  : seenunseen_rows_<ts>.csv (one row per pair and threshold) and seenunseen_summary_<ts>.csv (per threshold, over drives).
Run     : python addendum_boreas_seen_unseen.py --lodo_root R --registered_rows CSV --out DIR --freeze_tag TAG [--jobs 18]
"""
import argparse
import csv
import glob
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import g3_boreas as G
import registered_boreas as RB
import registered_radial as RR

TOL = 1e-9
NAMES = ("logit0", "p25_a08", "p25_a12")
ALPHAS = {"p25_a08": 0.08, "p25_a12": 0.12}


def thresholds(registered, held_out, seed):
    """Grid indices of NAMES for the network that left `held_out` out, from the registered rows (logit 0 is fixed)."""
    ks = [int(np.searchsorted(G.GRID, 0.0))]
    for al in (0.08, 0.12):
        hit = [r for r in registered if r["held_out"] == held_out and int(r["seed"]) == seed and r["pool"] == "primary_25"
               and r["variant"] == "crc_drive" and abs(float(r["alpha"]) - al) < 1e-6]
        if len(hit) != 1:
            raise SystemExit(f"registered row not found for {held_out} seed {seed} alpha {al}")
        ks.append(int(hit[0]["k"]))
    return np.array(ks)


def pack(S, ks, mask=None):
    """Ids and the loss and false-alarm values at thresholds `ks` of the frames of stream S selected by `mask`."""
    m = np.ones(len(S["ids"]), bool) if mask is None else mask
    return dict(ids=[i for i, f in zip(S["ids"], m) if f], loss=S["loss"][m][:, ks], fa=S["fa"][m][:, ks])


def net_packs(held_out, seed, lodo_root, registered):
    """(unseen pack of the network's test drive, {drive: seen pack of that drive's validation frames}) for one network."""
    run = f"{lodo_root}/{held_out}/runs/seed{seed}"
    test, val = RB.load_curves(run, "test", 1), RB.load_curves(run, "val", 1)
    unseen = pack(test, thresholds(registered, held_out, seed))
    seen = {}
    for d, idx in RB.by_drive(val).items():
        m = np.zeros(len(val["ids"]), bool); m[idx] = True
        seen[d] = pack(val, thresholds(registered, d, seed), m)
    return unseen, seen


def work(args):
    t0 = time.time()
    out = net_packs(*args)
    print(f"{args[0]} seed {args[1]}: {time.time() - t0:.0f} s", flush=True)
    return out


def check_identity(unseen, registered):
    """Mean test loss over alpha of every unseen network against the registered loss_ratio; returns the count or exits."""
    n = 0
    for (d, s), u in unseen.items():
        for j, name in ((1, "p25_a08"), (2, "p25_a12")):
            al = ALPHAS[name]
            ref = [r for r in registered if r["held_out"] == d and int(r["seed"]) == s and r["pool"] == "primary_25"
                   and r["variant"] == "crc_drive" and abs(float(r["alpha"]) - al) < 1e-6][0]
            got = float(np.mean(u["loss"][:, j])) / al
            if abs(got - float(ref["loss_ratio"])) > TOL:
                raise SystemExit(f"identity check failed for {d} seed {s} {name}: {ref['loss_ratio']} against {got}")
            n += 1
    return n


def paired_rows(unseen, seen):
    """Rows (one per held-out drive d, seed, seen network i, threshold) on the frames of d in the validation part of network i.
    unseen[(d, s)] and seen[(i, s)][d] are packs; every seen frame must be among the unseen test frames of d."""
    rows = []
    for (i, s), by_d in seen.items():
        for d, sp in by_d.items():
            if d == i:
                continue
            up = unseen[(d, s)]
            pos = {f: k for k, f in enumerate(up["ids"])}
            missing = [f for f in sp["ids"] if f not in pos]
            if missing:
                raise SystemExit(f"{len(missing)} validation frames of {d} (network {i}) are not test frames of its own network")
            sel = np.array([pos[f] for f in sp["ids"]])
            for j, name in enumerate(NAMES):
                rows.append(dict(drive=d, seed=s, seen_net=i, threshold=name, n_frames=len(sel),
                                 loss_seen=float(sp["loss"][:, j].mean()), loss_unseen=float(up["loss"][sel, j].mean()),
                                 fa_seen=float(sp["fa"][:, j].mean()), fa_unseen=float(up["fa"][sel, j].mean())))
    return rows


def sign_test_p(neg, n):
    """Two-sided exact sign-test p value for `neg` of `n` informative drives below zero."""
    k = min(neg, n - neg)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def summarise(rows):
    """Per threshold: drive-level relative loss difference (seen - unseen)/unseen, sign count and test, mean false-alarm difference."""
    out = []
    for name in NAMES:
        R = [r for r in rows if r["threshold"] == name]
        drives = sorted({r["drive"] for r in R})
        rel, fad, ls, lu = [], [], [], []
        for d in drives:
            Rd = [r for r in R if r["drive"] == d]
            w = np.array([r["n_frames"] for r in Rd], float)
            s_, u_ = (np.array([r[c] for r in Rd]) @ w / w.sum() for c in ("loss_seen", "loss_unseen"))
            fs, fu = (np.array([r[c] for r in Rd]) @ w / w.sum() for c in ("fa_seen", "fa_unseen"))
            ls.append(s_); lu.append(u_); fad.append(fs - fu)
            rel.append((s_ - u_) / u_ if u_ > 0 else float("nan"))
        ok = [x for x in rel if x == x]
        neg = sum(x < 0 for x in ok)
        out.append(dict(threshold=name, n_drives=len(drives), mean_loss_seen=float(np.mean(ls)), mean_loss_unseen=float(np.mean(lu)),
                        mean_rel_diff=float(np.mean(ok)), min_rel_diff=float(min(ok)), max_rel_diff=float(max(ok)),
                        n_seen_lower=neg, n_informative=len(ok), sign_p=sign_test_p(neg, len(ok)),
                        mean_fa_diff=float(np.mean(fad)), max_abs_fa_diff=float(np.max(np.abs(fad)))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lodo_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--registered_rows", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    registered = list(csv.DictReader(open(a.registered_rows)))
    drives = sorted(os.path.basename(d) for d in glob.glob(f"{a.lodo_root}/boreas-*"))
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    keys = [(d, s) for d in drives for s in a.seeds]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(d, s, a.lodo_root, registered) for d, s in keys]))
    unseen = {k: r[0] for k, r in zip(keys, res)}
    seen = {k: r[1] for k, r in zip(keys, res)}
    print("identity check passed for", check_identity(unseen, registered), "unseen networks x alphas", flush=True)
    rows = paired_rows(unseen, seen)
    RR.write_new(f"{a.out}/seenunseen_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/seenunseen_summary_{ts}.csv", summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
