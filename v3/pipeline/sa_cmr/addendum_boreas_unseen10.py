"""Boreas drive rule calibrated on the ten clear extra drives that the networks never saw (addendum B14).

Purpose : the registered pools mix drives seen in training (primary_25) or keep five drives with remnant snow (unseen_15). The
          pool unseen_10 = unseen_15 without the remnant-snow drives is disjoint from the training drives and has no remnant snow.
          Same leave-one-drive-out protocol, rules, stride and evaluation as registered_boreas.py; only the pool is new.
Identity: the pool unseen_15 is recomputed with the same code and must equal the registered rows (loss_ratio and pfa, 1e-9) for
          every network, rule and alpha of this run; otherwise the run stops.
Input   : --lodo_root, --new_root (as registered_boreas.py), --registered_rows (boreas_rows_*.csv of the registered run),
          --freeze_tag, --out; optional --alphas (default 0.12, the only registered target feasible with ten units).
Output  : unseen10_rows_<ts>.csv and unseen10_summary_<ts>.csv in --out (new files only).
Run     : python addendum_boreas_unseen10.py --lodo_root R --new_root N --registered_rows CSV --out DIR --freeze_tag TAG [--jobs 18]
"""
import argparse
import csv
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import yaml

import registered_boreas as RB
import registered_radial as RR

TOL = 1e-9


def unseen10_drives(config_path):
    """Extra drives of the nominal pool without the five remnant-snow drives (ten drives)."""
    ex = yaml.safe_load(open(config_path))["boreas"]["extra_drives"]
    remnant = {f"boreas-{d}" for d in ex["remnant_snow_5"]}
    return [f"boreas-{d}" for d in ex["nominal_pool_add"] if f"boreas-{d}" not in remnant]


def net_rows(held_out, seed, lodo_root, new_root, config_path, alphas, stride):
    """Rows of the pools unseen_15 (identity check) and unseen_10 for the network that left `held_out` out."""
    lodo_run = f"{lodo_root}/{held_out}/runs/seed{seed}"
    pl = RB.pools(config_path, [], held_out)
    pools = {"unseen_15": pl["unseen_15"], "unseen_10": unseen10_drives(config_path)}
    new = {}
    for d in pools["unseen_15"]:
        hits = glob.glob(f"{new_root}/{held_out}/b*/{d}/seed{seed}")
        if hits:
            new[d] = hits[0]
    cal = {}                      # the two pools hold only extra drives, so the validation part of the original drives is not needed
    for d, folder in new.items():
        T = RB.load_curves(folder, "test", stride)
        cal[d] = dict(loss=T["loss"], fa=T["fa"], valid=T["valid"])
    ev = RB.load_curves(lodo_run, "test", 1)
    rows = []
    for pool, drives in pools.items():
        have = [d for d in drives if d in cal]
        for (rule, al), (k, ok, n) in RB.rules(cal, have, alphas, max(1, RB.BLOCK // stride)).items():
            rows.append(dict(held_out=held_out, seed=seed, pool=pool, tier="record" if rule == "crc_drive" else rule, alpha=al,
                             variant=rule, n_units=n, feasible=int(ok), k=k, **RB.evaluate(ev, k, al)))
    return rows


def work(args):
    t0 = time.time()
    rows = net_rows(*args)
    print(f"{args[0]} seed {args[1]}: {time.time() - t0:.0f} s", flush=True)
    return rows


def check_identity(rows, registered):
    """Compare the unseen_15 rows with the registered rows (loss_ratio, pfa); returns the number of compared rows or exits."""
    ref = {(r["held_out"], int(r["seed"]), r["pool"], r["variant"], round(float(r["alpha"]), 6)): r for r in registered}
    n = 0
    for r in rows:
        if r["pool"] != "unseen_15":
            continue
        key = (r["held_out"], int(r["seed"]), r["pool"], r["variant"], round(float(r["alpha"]), 6))
        if key not in ref:
            raise SystemExit(f"identity check: no registered row for {key}")
        for col in ("loss_ratio", "pfa"):
            if abs(float(ref[key][col]) - float(r[col])) > TOL:
                raise SystemExit(f"identity check failed for {key}, {col}: {ref[key][col]} against {r[col]}")
        n += 1
    if n == 0:
        raise SystemExit("identity check: no unseen_15 rows to compare")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lodo_root", required=True); ap.add_argument("--new_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--registered_rows", required=True); ap.add_argument("--freeze_tag", required=True)
    ap.add_argument("--stride", type=int, default=4); ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.12])
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    cfg = os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")
    drives = sorted(os.path.basename(d) for d in glob.glob(f"{a.lodo_root}/boreas-*"))
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(d, s, a.lodo_root, a.new_root, cfg, a.alphas, a.stride) for d in drives for s in a.seeds]))
    rows = [r for rr in res for r in rr]
    registered = list(csv.DictReader(open(a.registered_rows)))
    print("identity check passed for", check_identity(rows, registered), "unseen_15 rows", flush=True)
    RR.write_new(f"{a.out}/unseen10_rows_{ts}.csv", rows)
    RR.write_new(f"{a.out}/unseen10_summary_{ts}.csv", RB.summarise(rows))
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
