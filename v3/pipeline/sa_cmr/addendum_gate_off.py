"""Post-hoc analysis: the online rule on the weather drives with the sensor-health gate switched off (prediction P4.4).

Purpose : the registered run used the gate only in its on position. P4.4 says that without the gate the false-alarm probability of delayed
          online control rises by at least 0.10 (absolute) on at least two of the three drives with faulty or snow-covered lidar labels.
          This script runs the same pipeline as registered_boreas_tn4.py with the gate patched to accept every frame, so that frames whose
          labels are faulty feed the queue and count as clean frames.
Method  : SensorHealthGate.fit is replaced by a gate with infinite bounds; nothing else changes (same networks, pools, strides, policies).
Guard   : a freeze tag of this analysis must exist and the registered files must be unchanged since it (`registered_radial.check_freeze`).
Input   : export roots (as in registered_boreas_tn4.py), --out, --freeze_tag; --drives keeps only the listed weather drives.
Output  : g3_gate_off_rows_<time>.csv (columns as g3_rows with setting = gate_off), never overwritten.
Run     : python addendum_gate_off.py --export_roots R1 R2 ... --out DIR --freeze_tag TAG [--drives D1 D2 D3]
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import yaml

import registered_boreas_tn4 as T4
import registered_radial as RR
import sa_cmr_core as C

FAULTY_DRIVES = ["boreas-2021-01-26-11-22", "boreas-2021-11-28-09-18", "boreas-2021-07-20-17-33"]   # the three drives of P4.4


def gate_off():
    """Replace the fitted gate by one that accepts every frame."""
    C.SensorHealthGate.fit = classmethod(lambda cls, *a, **k: cls(low_ratio=float("-inf"), high_ratio=float("inf")))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export_roots", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freeze_tag", required=True); ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=10); ap.add_argument("--seeds", type=int, nargs="+", default=T4.SEEDS)
    ap.add_argument("--drives", nargs="+", default=FAULTY_DRIVES)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    a = ap.parse_args()
    RR.check_freeze(a.freeze_tag, RR.REGISTERED_FILES, a.repo)
    cfg = os.path.join(a.repo, "v3", "plan", "config_prereg.yaml")
    alphas = yaml.safe_load(open(cfg))["boreas"]["alpha_safe_abs"]
    clear, _, weather = T4.drive_lists(cfg)
    weather = {d: c for d, c in weather.items() if d in a.drives}
    tasks = [(a.export_roots, d, s, a.stride) for s in a.seeds for d in clear] + [(a.export_roots, d, s, 1) for s in a.seeds for d in weather]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(T4.curves_task, tasks))
    by = {}
    for d, s, c in res:
        by.setdefault((s, d in weather), {})[d] = c
    gate_off()
    rows = []
    for s in a.seeds:
        for r in T4.tn4_rows(by[(s, False)], by[(s, True)], {"clear_15": clear}, weather, s, alphas, a.stride):
            rows.append(dict(r, setting="gate_off"))
    os.makedirs(a.out, exist_ok=True)
    RR.write_new(f"{a.out}/g3_gate_off_rows_{time.strftime('%Y%m%d_%H%M%S')}.csv", rows)
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
