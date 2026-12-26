"""Write numbers_spec_addendum.yaml: macro entries of the post-hoc blind-zone table of the supplement.

Purpose : realized P_M/alpha and P_FA of registered thresholds with and without the cells closer than the cut-off range (addendum B1).
Input   : none; the file is v3/results/addenda/blind_zone_cells_*_v2.csv written by addendum_blind_zone.py (post-hoc, dated).
Output  : numbers_spec_addendum.yaml (a spec for make_numbers.py).
Run     : python gen_addendum_spec.py
"""
import yaml

CSV = "results/addenda/blind_zone_cells_*_v2.csv"
RULES = {"v1": ("V1", None), "v3a": ("V3a", None), "v4": ("V4", 0.10), "plug": ("plugin", None)}
TIERS = {"R": ("record", 0.08), "S": ("sub15", 0.04)}
CUTS = {"all": 0.0, "cut": 9.0}


def entries():
    out = []
    for rk, (variant, av) in RULES.items():
        for tk, (tier, alpha) in TIERS.items():
            for ck, cut in CUTS.items():
                for metric, column, div in (("pm", "pm_cut", "alpha"), ("pfa", "pfa_cut", None)):
                    where = dict(variant=variant, tier=tier, alpha=alpha, cutoff_m=cut)
                    if av is not None:
                        where["alpha_veh"] = av
                    e = dict(name=f"bz_{rk}_{tk}_{ck}_{metric}", where=where, column=column, agg="mean", fmt="{:.2f}", csv=CSV, stage="registered")
                    if div:
                        e["divide_by"] = div
                    out.append(e)
    return out


def main():
    yaml.safe_dump(entries(), open("numbers_spec_addendum.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    print(len(entries()), "entries")


if __name__ == "__main__":
    main()
