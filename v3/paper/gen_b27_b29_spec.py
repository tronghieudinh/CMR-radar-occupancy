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
DAYS = "results/addenda/b33_day_summary_*.csv"
GAPS = "results/addenda/b33_gap_summary_*.csv"
TEMP = "results/addenda/b33_tempsplit_summary_*.csv"
DIRS = {"a": "2020-11-22->2020-11-21", "b": "2020-11-21->2020-11-22"}
DAY_ALPHAS = {"a": {"006": 0.06, "008": 0.08, "010": 0.10}, "b": {"010": 0.10, "012": 0.12}}
GAP_VALUES = (0, 5, 10, 15, 20, 25, 30)
VEHS = "results/addenda/b35_vehicles_summary_*.csv"
ETAS = "results/addenda/b35_eta_summary_*.csv"
EDGEC = "results/addenda/b35_edge_cells_*.csv"
LTSS = "results/addenda/b35_ltssplit_summary_*.csv"
SEENUN = "results/addenda/seenunseen_summary_*.csv"   # B37: Boreas calibration drives seen or unseen in training
UD = "results/addenda/b39_unit_distribution_*.csv"   # B39b: spread of the loss over the evaluation units
UD_ROWS = {"r3a8": "RADIal V3a recording alpha 0.08", "r1a8": "RADIal V1 recording alpha 0.08", "r1a10": "RADIal V1 recording alpha 0.1",
           "bp": "Boreas drive rule primary_25 alpha 0.08", "bu": "Boreas drive rule unseen_15 alpha 0.08"}
GM = "results/addenda/b39a_grid_resolution_summary_*.csv"   # B39a: fixed grid against rank-based candidates under monotone maps
GM_MAPS = {"exp": "exp(x/8)", "tanh": "tanh(x/10)", "cube": "x^3"}
B40 = {"s": "b40sel", "l": "b40last"}   # B40: extended grid, selected and last-epoch networks
R2 = {"s": "b43selected", "l": "b43last"}   # B43: rule R2 (common yardstick) on the registered-split networks
H3_SUM = "results/addenda/b42_threeway_summary_*.csv"   # B42: networks trained with a separate selection set
H3_ROWS = "results/addenda/b42_threeway_rows_*.csv"   # one row per network and target
H3_TN2 = "results/addenda/b42_tn2_rows_*.csv"
GAPC = "results/addenda/b46_gap_choice_*.csv"           # B46: gap chosen on the selection recordings
GAPE = "results/addenda/b46_gap_eval_summary_*.csv"
SU_NAMES = {"l0": "logit0", "a08": "p25_a08", "a12": "p25_a12"}
BANDS = {"all": "all", "near": "0-15", "mid": "15-30", "far": "30-50"}
ETA_SETTINGS = {"static": "static", "005": "eta_0.005", "01": "eta_0.01", "02": "eta_0.02", "05": "eta_0.05", "1": "eta_0.1"}
G3 = "results/registered/g3_rows_*.csv"
POLICIES = {"static": "static", "alwaysfb": "always_fb_rho2.0", "dt20": "trigger_Dt_rho2.0", "oracle": "oracle", "aciun40": "aci_unclipped_d40"}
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
    for dk, dname in DIRS.items():         # B33a: calibration on one day, evaluation on the other (V3a); day-out and random splits of the same sizes
        for ak, al in DAY_ALPHAS[dk].items():
            for kind in ("day", "random"):
                w = dict(direction=dname, kind=kind, alpha=al, variant="V3a")
                out.append(e(f"dy_{dk}_{ak}_{kind}_own", DAYS, w, "own_ratio_rec", "mean"))
                out.append(e(f"dy_{dk}_{ak}_{kind}_pfa", DAYS, w, "pfa", "mean", "{:.3f}"))
                out.append(e(f"dy_{dk}_{ak}_{kind}_max", DAYS, w, "own_rec_max_network", "mean"))
            out.append(e(f"dy_{dk}_{ak}_day_over", DAYS, dict(direction=dname, kind="day", alpha=al, variant="V3a"), "own_rec_networks_over_1", "mean", "{:.0f}"))
        out.append(e(f"dy_{dk}_ncal", DAYS, dict(direction=dname, kind="day", variant="V3a", alpha=min(DAY_ALPHAS[dk].values())), "n_cal", "mean", "{:.0f}"))
        out.append(e(f"dy_{dk}_ntest", DAYS, dict(direction=dname, kind="day", variant="V3a", alpha=min(DAY_ALPHAS[dk].values())), "n_test", "mean", "{:.0f}"))
    for g in GAP_VALUES:                   # B33b: gap sweep of the sub-block tier
        for ak, al in (("a04", 0.04), ("a08", 0.08)):
            w = dict(gap=g, alpha=al)
            out.append(e(f"gp_{g}_{ak}_own", GAPS, w, "own_ratio_rec", "mean"))
            out.append(e(f"gp_{g}_{ak}_pm", GAPS, w, "pm_ratio", "mean"))
            out.append(e(f"gp_{g}_{ak}_pfa", GAPS, w, "pfa", "mean", "{:.3f}"))
            out.append(e(f"gp_{g}_{ak}_max", GAPS, w, "own_rec_max_network", "mean"))
        out.append(e(f"gp_{g}_n", GAPS, dict(gap=g, alpha=0.04), "n_units", "mean", "{:.0f}"))
    for vk, vn in (("none", "none"), ("sep", "fit_separate"), ("same", "fit_same")):   # B33c: temperature by band fitted on separate recordings
        for ak, al in (("a08", 0.08), ("a10", 0.1)):
            w = dict(variant=vn, alpha=al)
            out.append(e(f"tp_{vk}_{ak}_pm", TEMP, w, "pm_ratio", "mean", "{:.3f}"))
            out.append(e(f"tp_{vk}_{ak}_pfa", TEMP, w, "pfa", "mean", "{:.3f}"))
            out.append(e(f"tp_{vk}_{ak}_max", TEMP, w, "own_rec_max_network", "mean", "{:.3f}"))
    for rule in ("V3a", "V4"):             # B35a: vehicle detection by range band and window coverage
        for bk, bn in BANDS.items():
            w = dict(rule=rule, band=bn)
            for key, col, fmt in (("max", "miss_max", "{:.3f}"), ("c25", "miss_cov25", "{:.3f}"), ("c50", "miss_cov50", "{:.3f}"), ("cov", "mean_coverage", "{:.2f}"),
                                  ("n", "n_vehicles", "{:.0f}")):
                out.append(e(f"vh_{rule}_{bk}_{key}", VEHS, w, col, "mean", fmt))
    for vk, vn in (("none", "none"), ("sep", "fit_separate"), ("same", "fit_same")):   # B35b: local temperature scaling (LTS) fitted on separate recordings
        for ak, al in (("a08", 0.08), ("a10", 0.1)):
            w = dict(variant=vn, alpha=al)
            out.append(e(f"ltsp_{vk}_{ak}_pm", LTSS, w, "pm_ratio", "mean", "{:.3f}"))
            out.append(e(f"ltsp_{vk}_{ak}_pfa", LTSS, w, "pfa", "mean", "{:.3f}"))
            out.append(e(f"ltsp_{vk}_{ak}_max", LTSS, w, "own_rec_max_network", "mean", "{:.3f}"))
    for uk, uv in SU_NAMES.items():        # B37: paired comparison on identical frames
        w = dict(threshold=uv)
        for col, key, f in (("mean_rel_diff", "rel", "{:.3f}"), ("min_rel_diff", "min", "{:.2f}"), ("max_rel_diff", "max", "{:.2f}"),
                            ("n_seen_lower", "low", "{:.0f}"), ("sign_p", "p", "{:.2f}"), ("mean_fa_diff", "fa", "{:.3f}"),
                            ("max_abs_fa_diff", "famax", "{:.3f}"), ("mean_loss_seen", "ls", "{:.3f}"), ("mean_loss_unseen", "lu", "{:.3f}")):
            out.append(e(f"su_{uk}_{key}", SEENUN, w, col, "mean", f))
    for mk, mv in GM_MAPS.items():         # B39a
        for lk, lv in (("v1", "V1"), ("v3", "V3a")):
            w = dict(map=mv, variant="F", loss=lv)
            for key, col, f in (("sm", "mean_share_differ", "{:.4f}"), ("sx", "max_share_differ", "{:.4f}"), ("own", "max_abs_own_rel_change", "{:.2f}"),
                                ("pfa", "max_abs_pfa_rel_change", "{:.2f}"), ("le1", "share_shift_le_1_step", "{:.1f}"), ("shm", "max_shift_steps", "{:.1f}")):
                out.append(e(f"gm_{mk}_{lk}_{key}", GM, w, col, "mean", f))
            out.append(e(f"gm_{mk}_{lk}_rcells", GM, dict(map=mv, variant="R", loss=lv), "max_cells_differ", "mean", "{:.0f}"))
    out.append(e("gm_all_sx", GM, dict(variant="F"), "max_share_differ", "max", "{:.3f}"))
    out.append(e("gm_all_own", GM, dict(variant="F"), "max_abs_own_rel_change", "max", "{:.2f}"))
    out.append(e("gm_all_pfa", GM, dict(variant="F"), "max_abs_pfa_rel_change", "max", "{:.2f}"))
    out.append(e("gm_all_rcells", GM, dict(variant="R"), "max_cells_differ", "max", "{:.0f}"))
    for bk, bn in B40.items():             # B40
        for ak, al in (("a08", 0.08), ("a10", 0.1)):
            sm, rw, st = (f"results/addenda/{bn}_{x}_*.csv" for x in ("selection_summary", "selection_rows", "stability_summary"))
            sm, rw, st = (sm.replace("_*.csv", "_2026*.csv"), rw.replace("_*.csv", "_2026*.csv"), st.replace("_*.csv", "_2026*.csv"))
            w = dict(alpha=al)
            for key, col, f in (("own", "chosen_own_ratio_rec", "{:.3f}"), ("max", "chosen_rec_ratio_max_over_networks", "{:.2f}"), ("pfa", "chosen_pfa", "{:.3f}"),
                                ("regpfa", "registered_pfa", "{:.3f}"), ("pm", "chosen_pm_roi", "{:.3f}"), ("edge", "share_chosen_at_grid_edge", "{:.2f}")):
                out.append(e(f"se_{bk}_{ak}_{key}", sm, w, col, "mean", f))
            out.append(e(f"se_{bk}_{ak}_regpm", rw, w, "registered_pm_roi", "mean", "{:.3f}"))
            out.append(e(f"se_{bk}_{ak}_rows", sm, w, "rows", "mean", "{:.0f}"))
            out.append(e(f"se_{bk}_{ak}_corner", rw, dict(alpha=al, chosen="r5_m0.90"), "split", "count", "{:.0f}"))
            for key, col, f in (("d", "delta_mean", "{:.2f}"), ("dmax", "delta_max", "{:.2f}"), ("d0", "share_networks_delta0", "{:.1f}"), ("reg", "share_full_is_registered", "{:.1f}")):
                out.append(e(f"se_{bk}_{ak}_{key}", st, w, col, "mean", f))
    for rk, rn in R2.items():              # B43
        for ak, al in (("a08", 0.08), ("a10", 0.1)):
            path = f"results/addenda/{rn}_r2_summary_2026*.csv"
            for key, col, f in (("yard", "r2_yard_ratio_rec", "{:.2f}"), ("over", "share_rows_yard_over_1", "{:.3f}"), ("corner", "share_corner_r5_m0_9", "{:.2f}"),
                                ("edge", "share_at_grid_edge", "{:.2f}"), ("pfa", "r2_pfa", "{:.3f}"), ("pm", "r2_pm_roi", "{:.3f}"), ("max", "yard_max_over_networks", "{:.2f}"),
                                ("reg", "share_registered_chosen", "{:.1f}")):
                out.append(e(f"rt_{rk}_{ak}_{key}", path, dict(alpha=al), col, "mean", f))
    for ak, al in (("a06", 0.06), ("a08", 0.08), ("a10", 0.1)):    # B42 (H3)
        for key, col, f in (("own", "registered_own_ratio_rec", "{:.3f}"), ("pfa", "registered_pfa", "{:.3f}"), ("pm", "registered_pm_roi", "{:.3f}"),
                            ("r1own", "chosen_own_ratio_rec", "{:.3f}"), ("r1pfa", "chosen_pfa", "{:.3f}"), ("r1pm", "chosen_pm_roi", "{:.3f}"),
                            ("r2yard", "r2_yard_ratio_rec", "{:.2f}"), ("r2over", "r2_networks_over_1", "{:.0f}"), ("r2pfa", "r2_pfa", "{:.3f}"),
                            ("r2pm", "r2_pm_roi", "{:.3f}"), ("r2edge", "r2_share_at_grid_edge", "{:.1f}")):
            out.append(e(f"h3_{ak}_{key}", H3_SUM, dict(alpha=al), col, "mean", f))
    for ak, al in (("a08", 0.08), ("a10", 0.1)):    # B42 (H3): largest network and number of networks above 1, for Table III(a)
        out.append(e(f"h3_{ak}_max", H3_ROWS, dict(alpha=al), "registered_own_ratio_rec", "max", "{:.3f}"))
        out.append(e(f"h3_{ak}_nets", H3_SUM, dict(alpha=al), "registered_networks_over_1", "mean", "{:.0f}"))
    out.append(e("h3_veh_mean", H3_TN2, dict(tier="record", variant="V4", alpha=0.08, alpha_veh=0.1), "veh_miss_pooled", "mean", "{:.3f}"))
    out.append(e("h3_veh_max", H3_TN2, dict(tier="record", variant="V4", alpha=0.08, alpha_veh=0.1), "veh_miss_pooled", "max", "{:.3f}"))
    out.append(e("h3_vehu_max", H3_TN2, dict(tier="record", variant="V4", alpha=0.08, alpha_veh=0.1), "veh_miss_unit", "max", "{:.3f}"))
    out.append(e("h3_vehu_mean", H3_TN2, dict(tier="record", variant="V4", alpha=0.08, alpha_veh=0.1), "veh_miss_unit", "mean", "{:.3f}"))
    for key, col in (("gsel", "g_sel_main"), ("gsens", "g_sel_sustained"), ("gcal", "g_cal18_main"), ("q5", "q5"), ("q50", "q50"), ("q95", "q95")):
        out.append(e(f"gp_sel_{key}", GAPC, {}, col, "mean", "{:.0f}"))
    for gk, gv in (("12", 12), ("15", 15), ("10", 10)):
        for ak, al in (("a04", 0.04), ("a08", 0.08)):
            w = dict(gap=gv, alpha=al)
            for key, col, f in (("own", "own_ratio_rec", "{:.3f}"), ("max", "own_rec_max_network", "{:.3f}"), ("pfa", "pfa", "{:.3f}"), ("pm", "pm_ratio", "{:.2f}"), ("n", "n_units", "{:.0f}")):
                out.append(e(f"gp_ev{gk}_{ak}_{key}", GAPE, w, col, "mean", f))
    for uk, uv in UD_ROWS.items():         # B39b
        for col, key, f in (("n_units", "n", "{:.0f}"), ("mean", "mean", "{:.2f}"), ("median", "med", "{:.2f}"), ("sd", "sd", "{:.2f}"), ("q10", "q10", "{:.2f}"),
                            ("q90", "q90", "{:.2f}"), ("unit_mean_min", "lo", "{:.2f}"), ("unit_mean_max", "hi", "{:.2f}"),
                            ("share_units_over1_pairs", "sh", "{:.3f}"), ("n_units_mean_over1", "over", "{:.0f}")):
            out.append(e(f"ud_{uk}_{key}", UD, dict(label=uv), col, "mean", f))
    for sk, sv in ETA_SETTINGS.items():    # B35c: step-size trade-off
        w = dict(setting=sv)
        out.append(e(f"et_{sk}_loss", ETAS, w, "ratio_clean", "mean"))
        out.append(e(f"et_{sk}_med", ETAS, w, "median_ratio_clean", "mean"))
        out.append(e(f"et_{sk}_pfa", ETAS, w, "pfa", "mean", "{:.3f}"))
        out.append(e(f"et_{sk}_deg", ETAS, w, "deg_rate", "mean", "{:.2f}"))
    out.append(e("ed_radial_maxrow", EDGEC, dict(dataset="RADIal", kind="edge"), "row_end", "max", "{:.0f}"))   # B35d: last row of any RADIal edge cell
    out.append(e("ed_radial_runs", EDGEC, dict(dataset="RADIal", kind="edge"), "col", "count", "{:.0f}"))
    for k, m in POLICIES.items():          # 95% interval of the mean loss over alpha, resampling the 15 weather drives first (then the seeds of a drive)
        for side, agg in (("lo", "boot_lo"), ("hi", "boot_hi")):
            d = e(f"shci_{k}_{side}", G3, dict(method=m, alpha=0.08, pool="clear_15"), "ratio_clean", agg)
            d["cluster"] = "drive"
            out.append(d)
    return out


def main():
    with open("numbers_spec_b27_b29.yaml", "x") as f:   # overwrite-ok: a generated spec; "x" refuses an existing file, delete it to regenerate
        yaml.safe_dump(entries(), f, sort_keys=False)


if __name__ == "__main__":
    main()
