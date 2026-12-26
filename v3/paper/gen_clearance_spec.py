"""Write numbers_spec_clearance.yaml: macro entries of the swept-cell and clearance tables (addendum B24, results in B26).

Purpose : mean over the ten networks of the path-found share, the cell and segment collision shares at the registered thresholds
          (cs_<planner>_<method>_*), and of the recalibrated clearance rule (cc_<d_min>_*), read from the result files of the run.
Input   : none; files v3/results/addenda/clearance_swept_*_b24_swept.csv and _clearance.csv written by clearance_swept_check.py.
Output  : numbers_spec_clearance.yaml (a spec for make_numbers.py).
Run     : python gen_clearance_spec.py
"""
import yaml

SWEPT = "results/addenda/clearance_swept_*_b24_swept.csv"
CLEAR = "results/addenda/clearance_swept_*_b24_clearance.csv"
PLANNERS = {"a": "astar", "l": "lattice"}
METHODS = {"H": "global_H", "K": "corridor_K", "KG": "corridor_KG"}
SWEPT_STATS = {"found": ("found", "mean"), "fc": ("found_and_coll", "mean"), "sw": ("found_and_swept", "mean"),
               "swmax": ("found_and_swept", "max")}
DMIN = {"0": 0.0, "05": 0.5, "10": 1.0}
CLEAR_STATS = {"found": "found", "fcd": "found_and_coll_d", "fck0": "found_and_coll_d_at_k0", "pfa": "pfa_roi", "fcdmax": None}


def entries():
    out = []
    for pk, pl in PLANNERS.items():
        for mk, m in METHODS.items():
            for sk, (col, agg) in SWEPT_STATS.items():
                out.append(dict(name=f"cs_{pk}_{mk}_{sk}", where=dict(planner=pl, method=m), column=col, agg=agg,
                                fmt="{:.3f}" if sk == "found" else "{:.4f}", csv=SWEPT, stage="registered"))
    for dk, d in DMIN.items():
        for sk, col in CLEAR_STATS.items():
            if sk == "fcdmax":
                out.append(dict(name=f"cc_{dk}_fcdmax", where=dict(d_min=d), column="found_and_coll_d", agg="max", fmt="{:.3f}", csv=CLEAR,
                                stage="registered"))
            else:
                out.append(dict(name=f"cc_{dk}_{sk}", where=dict(d_min=d), column=col, agg="mean", fmt="{:.3f}", csv=CLEAR, stage="registered"))
        if dk == "10":                                # networks whose threshold is index 0 (all-obstacle mask); the other clearances have none
            out.append(dict(name="cc_10_nmask", where=dict(d_min=d, k=0), column="k", agg="count", fmt="{:.0f}", csv=CLEAR, stage="registered"))
    return out


def main():
    yaml.safe_dump(entries(), open("numbers_spec_clearance.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    print(len(entries()), "entries")


if __name__ == "__main__":
    main()
