"""Write numbers_spec_exchangeability.yaml: macro entries of the unit diagnostics (addendum B23, results in B25).

Purpose : ICC(1), Spearman correlation with recording time and its permutation p, Kendall's W, and the range of the unit means, for
          each set of units (RADIal test recordings with the proposed and the V1 rule, Boreas held-out drives).
Input   : none; the file is v3/results/addenda/exchangeability_*_b23_summary.csv written by exchangeability_diagnostics.py.
Output  : numbers_spec_exchangeability.yaml (a spec for make_numbers.py); macros ex_<set>_<stat>.
Run     : python gen_exchangeability_spec.py
"""
import yaml

CSV = "results/addenda/exchangeability_*_b23_summary.csv"
SETS = {"rv3a": "radial_v3a_rec_a08", "rv1a8": "radial_v1_rec_a08", "rv1a10": "radial_v1_rec_a10", "bor": "boreas_drive_a08"}
STATS = {"icc": ("icc1", "{:.2f}"), "rho": ("spearman_time", "{:.2f}"), "p": ("p_permutation", "{:.2f}"), "w": ("kendall_w", "{:.2f}"),
         "min": ("min_unit", "{:.2f}"), "max": ("max_unit", "{:.2f}"), "n": ("n_units", "{:.0f}")}


def entries():
    return [dict(name=f"ex_{k}_{s}", where={"set": v}, column=col, agg="mean", fmt=fmt, csv=CSV, stage="registered")
            for k, v in SETS.items() for s, (col, fmt) in STATS.items()]


def main():
    yaml.safe_dump(entries(), open("numbers_spec_exchangeability.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    print(len(entries()), "entries")


if __name__ == "__main__":
    main()
