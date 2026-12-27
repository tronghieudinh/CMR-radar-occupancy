"""Write numbers_spec_b27_b29.yaml: macro entries of addenda B27 (selection split), B28 (edge term on Boreas), B29 (short horizon, gate).

Purpose : numbers of the three analyses planned in B27 to B29 (results in B30 to B32), read from the result files of the run on the lab machine.
Input   : none; files v3/results/addenda/b27_selection_*.csv, b28_edge_*.csv, b29_*.csv.
Output  : numbers_spec_b27_b29.yaml (a spec for make_numbers.py).
Run     : python gen_b27_b29_spec.py
"""
import yaml

SEL = "results/addenda/b27_selection_summary_*.csv"
SELROWS = "results/addenda/b27_selection_rows_*.csv"
EDGE = "results/addenda/b28_edge_summary_*.csv"
PRE = "results/addenda/b29_short_horizon_prefix_*.csv"
ROL = "results/addenda/b29_short_horizon_rolling_*.csv"
GATE = "results/addenda/b29_gate_coverage_*.csv"
WINDOWS = (120, 600, 1200, 2400)
FAULTY = {"a": "boreas-2021-01-26-11-22", "b": "boreas-2021-07-20-17-33", "c": "boreas-2021-11-28-09-18"}
SNOW = "boreas-2021-01-26-10-59"


def e(name, csv, where, column, agg, fmt="{:.2f}"):
    return dict(name=name, where=where, column=column, agg=agg, fmt=fmt, csv=csv, stage="registered")


def entries():
    out = []
    for tag, al in (("a08", 0.08), ("a10", 0.1)):
        for key, col in (("chosen_rec", "chosen_own_ratio_rec"), ("reg_rec", "registered_own_ratio_rec"), ("chosen_pfa", "chosen_pfa"),
                         ("reg_pfa", "registered_pfa"), ("chosen_regloss", "chosen_registered_loss_ratio"), ("netmax", "chosen_rec_ratio_max_over_networks"),
                         ("over1", "chosen_rec_over_1_share"), ("dpfa", "pfa_chosen_minus_registered"), ("share_reg", "share_registered_chosen"),
                         ("met", "constraint_met")):
            out.append(e(f"sel_{tag}_{key}", SEL, dict(alpha=al), col, "mean", "{:.3f}" if "pfa" in key else "{:.2f}"))
        out.append(e(f"sel_{tag}_corner", SELROWS, dict(alpha=al, chosen="r15_m0.75"), "split", "count", "{:.0f}"))
        out.append(e(f"sel_{tag}_rows", SEL, dict(alpha=al), "rows", "mean", "{:.0f}"))
    for v, k in (("centre", "centre"), ("mu0", "mu0"), ("uniform", "uniform")):
        out.append(e(f"ed_{k}_pfa", EDGE, dict(variant=v), "pfa", "mean", "{:.3f}"))
        out.append(e(f"ed_{k}_own", EDGE, dict(variant=v), "own_ratio", "mean"))
        out.append(e(f"ed_{k}_uni", EDGE, dict(variant=v), "uniform_ratio", "mean"))
    out.append(e("ed_diff", EDGE, dict(variant="mu0_minus_centre_pfa"), "pfa", "mean", "{:.3f}"))
    out.append(e("ed_ownmax", EDGE, dict(variant="centre"), "own_max", "mean"))
    for w in WINDOWS:
        for tag, m in (("a", "aci_unclipped_d40"), ("s", "static")):
            out.append(e(f"pr{tag}_{w}_med", PRE, dict(method=m, window=w), "ratio", "median"))
            out.append(e(f"rl{tag}_{w}_q90", ROL, dict(method=m, window=w), "q90", "median"))
        out.append(e(f"pra_{w}_bound", PRE, dict(method="aci_unclipped_d40", window=w), "bound_ratio", "median", "{:.1f}"))
        out.append(e(f"pra_{w}_within", PRE, dict(method="aci_unclipped_d40", window=w), "within_bound", "mean"))
        out.append(e(f"pra_{w}_n", PRE, dict(method="aci_unclipped_d40", window=w), "ratio", "count", "{:.0f}"))
        out.append(e(f"rla_{w}_max", ROL, dict(method="aci_unclipped_d40", window=w), "max", "median"))
        out.append(e(f"rla_{w}_frac", ROL, dict(method="aci_unclipped_d40", window=w), "frac_above_1", "mean"))
    out.append(e("gt_open_med", GATE, dict(method="static"), "open_share", "median", "{:.3f}"))
    out.append(e("gt_open_min", GATE, dict(method="static"), "open_share", "min", "{:.2f}"))
    out.append(e("gt_snow_open", GATE, dict(method="static", drive=SNOW), "open_share", "mean", "{:.2f}"))
    out.append(e("gt_snow_run", GATE, dict(method="static", drive=SNOW), "longest_closed_run", "max", "{:.0f}"))
    for k, d in FAULTY.items():
        out.append(e(f"gt_f{k}_open", GATE, dict(method="aci_unclipped_d40", drive=d), "open_share", "mean"))
        out.append(e(f"gt_f{k}_lopen", GATE, dict(method="aci_unclipped_d40", drive=d), "loss_open", "mean", "{:.3f}"))
        out.append(e(f"gt_f{k}_lclosed", GATE, dict(method="aci_unclipped_d40", drive=d), "loss_closed", "mean", "{:.3f}"))
    return out


def main():
    with open("numbers_spec_b27_b29.yaml", "x") as f:   # overwrite-ok: a generated spec; "x" refuses an existing file, delete it to regenerate
        yaml.safe_dump(entries(), f, sort_keys=False)


if __name__ == "__main__":
    main()
