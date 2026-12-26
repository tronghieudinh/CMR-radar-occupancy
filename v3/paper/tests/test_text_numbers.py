"""Known-answer tests of text_numbers.py on small synthetic row lists."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import text_numbers as TN  # noqa: E402


def test_tn1_counts_valid_rows_and_negative_control():
    rows = [dict(transform="x^3", mask_cells_differ="0", grid_ties="0"), dict(transform="tanh(x/10)", mask_cells_differ="0", grid_ties="1"),
            dict(transform="sin(x) [NEGATIVE CONTROL]", mask_cells_differ="12", grid_ties="0"),
            dict(transform="sin(x) [NEGATIVE CONTROL]", mask_cells_differ="0", grid_ties="0")]
    o = TN.tn1_numbers(rows)
    assert o == {"tn1_rows": 2, "tn1_cells": 0, "tn1_ties": 1, "tn1_neg": 1, "tn1_negtot": 2}


def test_tn3_ratio_and_violating_runs_skip_infeasible():
    rows = [dict(rule="frame", alpha="0.08", feasible="1", mean_unit_loss="0.088", run_violation="1"),
            dict(rule="frame", alpha="0.08", feasible="1", mean_unit_loss="0.072", run_violation="0"),
            dict(rule="frame", alpha="0.08", feasible="0", mean_unit_loss="0.5", run_violation="1")]
    o = TN.tn3_numbers(rows)
    assert abs(o["tn3_frame_a08_ratio"] - 1.0) < 1e-12 and o["tn3_frame_a08_runs"] == 1 and o["tn3_frame_a08_n"] == 2


def test_tn2_ordering_counts_thresholds_not_above_v3a():
    mk = lambda v, k: dict(run="r", tier="record", alpha="0.08", variant=v, k=str(k), alpha_veh="0.1" if v == "V4" else "", pm_roi="0.02",   # noqa: E731
                           veh_miss_pooled="0.1", veh_miss_unit="0.05")
    rows = [mk("V3a", 10), mk("V4", 8), mk("V4", 10), mk("V4", 11)]
    o = TN.tn2_numbers(rows)
    assert o["tn2_p21_total"] == 3 and o["tn2_p21_ok"] == 2


def test_tn4_bound_and_ordering_counts():
    def row(m, drive, ratio, pfa, wb="", fb="0.0"):
        return dict(method=m, drive=drive, alpha="0.08", pool="clear_15", seed="2026", ratio_clean=str(ratio), pfa=str(pfa), within_bound=wb, frac_fallback=fb,
                    weather_class="x")
    rows = [row("aci_unclipped_d40", "d1", 1.0, 0.3, "1"), row("aci_unclipped_d40", "d2", 1.2, 0.3, "0"),
            row("trigger_Dt_rho2.0", "d1", 0.9, 0.2), row("always_fb_rho2.0", "d1", 0.7, 0.25),
            row("trigger_Dt_rho2.0", "d2", 0.9, 0.3), row("always_fb_rho2.0", "d2", 0.7, 0.25),
            row("static", "d1", 1.5, 0.1), row("static", "d2", 0.5, 0.1),
            row("aci_clipped_d40", "d1", 1.02, 0.3), row("aci_unclipped_d0", "d1", 1.0, 0.3)]
    o = TN.tn4_numbers(rows)
    assert o["tn4_bound_rows"] == 3 and o["tn4_bound_ok"] == 1          # the d0 row has no flag
    assert o["tn4_p42_20"] == 1 and o["tn4_p42_total"] == 2          # d2: the trigger has a higher PFA than the always-on rule
    assert abs(o["tn4_clip_maxdiff"] - 0.02) < 1e-12


def test_splits_and_online_sweep_counts():
    mk = lambda run, tier, a, pm, n: dict(run=run, variant="V3a", tier=tier, alpha=str(a), pm_roi=str(pm), pfa_roi="0.1", n_units=str(n),   # noqa: E731
                                          own_loss=str(0.5 * pm))      # safe loss half of the pooled miss rate in this toy data
    main_rows = [mk("x/radial_runs_balanced_fp32/seed2026", "record", 0.08, 0.04, 18), mk("x/radial_runs_balanced_fp32/seed2026", "sub15", 0.04, 0.05, 46)]
    split_rows = []
    for k, (pr, ps) in enumerate(((0.08, 0.02), (0.04, 0.08), (0.02, 0.04), (0.06, 0.03)), start=1):
        split_rows += [mk(f"y/radial_runs_split300{k}_fp32/seed2026", "record", 0.08, pr, 10 + k), mk(f"y/radial_runs_split300{k}_fp32/seed2026", "sub15", 0.04, ps, 40 + k)]
    o = TN.splits_numbers(split_rows, main_rows)
    assert abs(o["sp0_pm_r"] - 0.5) < 1e-12 and o["sp3_n_s"] == 43 and o["sp_over_s"] == 2 and o["sp_over_r"] == 0   # sub-block ratios 1.25, 0.5, 2, 1, 0.75: two above 1
    assert abs(o["sp0_own_r"] - 0.25) < 1e-12 and abs(o["sp1_own_s"] - 0.25) < 1e-12   # own = 0.5 * pm: 0.02/0.08 and 0.01/0.04
    assert o["sp_own_over_s"] == 0 and o["sp_own_over_r"] == 0 and abs(o["sp_max_own_s"] - 1.0) < 1e-12   # sub-block own ratios 0.625, 0.25, 1.0, 0.5, 0.375: none above 1
    on = TN.online_sweep_numbers([dict(method="aci_unclipped_d40", within_bound="1"), dict(method="aci_unclipped_d1", within_bound="0"), dict(method="static", within_bound="")])
    assert on == {"on_bound_rows": 2, "on_bound_ok": 1}


def test_vehicle_branch_binding_counts_networks_with_lower_vehicle_threshold():
    mk = lambda run, v, k, av="": dict(run=run, tier="record", alpha="0.08", variant=v, k=str(k), alpha_veh=av, pm_roi="0.02",          # noqa: E731
                                       veh_miss_pooled="0.1", veh_miss_unit="0.05")
    rows = [mk("a", "V3a", 10), mk("b", "V3a", 10), mk("a", "V4", 7, "0.1"), mk("b", "V4", 10, "0.1"), mk("a", "V4", 10, "0.2"), mk("b", "V4", 10, "0.2")]
    o = TN.tn2_numbers(rows)
    assert o["bind_v10"] == 1 and o["bind_v20"] == 0 and o["bind_total"] == 2


def test_boreas_frame_numbers_count_drives_and_networks_above_one():
    mk = lambda d, sd, ratio: dict(pool="sensitivity_20", variant="crc_frame", alpha="0.08", feasible="1", held_out=d, seed=str(sd), loss_ratio=str(ratio))   # noqa: E731
    rows = [mk("a", 1, 1.2), mk("a", 2, 0.9), mk("b", 1, 0.8), mk("b", 2, 0.7), dict(mk("c", 1, 5.0), pool="primary_25")]
    o = TN.boreas_frame_numbers(rows)
    assert o == {"bor_s20frame_drives_over": 1, "bor_s20frame_drives": 2, "bor_s20frame_nets_over": 1, "bor_s20frame_nets": 4}


def test_gate_and_p54_numbers():
    row = lambda d, pfa, nc, nv, pool="clear_15": dict(drive=d, method="aci_unclipped_d40", alpha="0.08", pool=pool, pfa=str(pfa), n_clean=str(nc), n_valid=str(nv))   # noqa: E731
    on = [row("d1", 0.50, 80, 100), row("d1", 0.60, 80, 100), row("d2", 0.30, 100, 100)]
    off = [row("d1", 0.60, 100, 100), row("d1", 0.70, 100, 100), row("d2", 0.30, 100, 100)]
    g = TN.gate_numbers(off, on)
    assert abs(g["gate_dpfa_max"] - 0.10) < 1e-12 and abs(g["gate_dpfa_min"]) < 1e-12 and abs(g["gate_closed_max"] - 0.2) < 1e-12 and g["gate_closed_min"] == 0
    p = lambda m, coll, hk, h, nc: dict(method=m, tier="record", alpha_c="0.1", pr_coll=str(coll), pr_coll_registered=str(coll), pr_H_K=str(hk), pr_H=str(h), coll_without_H_K=str(nc))   # noqa: E731
    o = TN.p54_numbers([p("corridor_K", 0.01, 0.05, 0.10, 0), p("corridor_K", 0.03, 0.07, 0.12, 0), p("global_H", 0.2, 0.1, 0.1, 1)])
    assert o["p54_rows"] == 3 and o["p54_viol"] == 1 and o["p54_nocover"] == 1 and abs(o["p54_K_H"] - 0.11) < 1e-12 and o["p54_match"] == 0


def test_lastepoch_numbers_means_nine_net_subset_and_p21_pairs():
    def r2(run, v, a, own, pm, pfa, veh="", av=""):
        return dict(run=run, variant=v, tier="record", alpha=str(a), alpha_veh=av, own_loss=str(own), pm_roi=str(pm), pfa_roi=str(pfa), veh_miss_pooled=str(veh))
    f26, f27, u26 = "x/radial_runs_balanced_fp32/seed2026", "x/radial_runs_balanced_fp32/seed2027", "x/radial_runs_balanced_unet_reversed/seed2026"
    last = []
    for run, own, pm in ((f26, 0.04, 0.05), (f27, 0.02, 0.03), (u26, 0.03, 0.04)):
        last += [r2(run, "V3a", 0.08, own, pm, 0.10), r2(run, "V3a", 0.10, own, pm, 0.10), r2(run, "V4", 0.08, "", "", 0.30, 0.02, "0.1"),
                 r2(run, "V3a", 0.08, own, pm, 0.10)]
    t3 = [dict(run=r, rule=ru, alpha="0.08", feasible="1", mean_unit_loss=str(m), run_violation=v)
          for r, m, v in ((f26, 0.088, "1"), (f27, 0.080, "0"), (u26, 0.080, "0")) for ru in ("frame", "record")]
    g4 = [dict(run=f27, tier="record", planner="astar", method="corridor_KG", alpha_c="0.1", pfa_roi="0.5", pr_found_and_coll="0.01")]
    vl = [dict(family="radial_runs_balanced_fp32", val_loss_selected="0.14", val_loss_last="0.22"),
          dict(family="radial_runs_balanced_unet_reversed", val_loss_selected="0.15", val_loss_last="0.16")]
    o = TN.lastepoch_numbers(last, last, t3, t3, g4, g4, vl)
    assert abs(o["le_own_a08_l"] - (0.04 + 0.02 + 0.03) / 0.08 / 3) < 1e-12 and abs(o["le_own_a08_n"] - (0.02 + 0.03) / 0.08 / 2) < 1e-12
    assert o["le_framenets_l"] == 1 and o["le_nets_l"] == 3 and o["le_nets_n"] == 2
    assert abs(o["le_frame_a08_l"] - (0.088 / 0.08 + 1.0 + 1.0) / 3) < 1e-12
    assert o["le_p21_pairs"] > 0 and o["le_p21_viol"] == 0 and abs(o["le_vl_fft_last"] - 0.22) < 1e-12


def test_bootstrap_numbers_tags_and_p_values():
    rows = [dict(kind="interval", loss="V1", rule="frame", alpha="0.08", mean_ratio="1.1", ci_low="0.9", ci_high="1.3", nets_above_1="10", p_value="", p_holm=""),
            dict(kind="interval", loss="V3a", rule="record", alpha="0.1", mean_ratio="0.5", ci_low="0.4", ci_high="0.6", nets_above_1="0", p_value="", p_holm=""),
            dict(kind="frame_minus_record", loss="V1", rule="frame-record", alpha="0.06", mean_ratio="0.9", ci_low="0.8", ci_high="1.1", nets_above_1="",
                 p_value="0.0001", p_holm="0.0003")]
    o = TN.bootstrap_numbers(rows)
    assert o["bs_frame_a08_m"] == 1.1 and o["bs_frame_a08_nets"] == 10 and o["bs_v3arecord_a10_hi"] == 0.6
    assert o["bs_cmp_a06_p"] == "$<0.001$" and o["bs_cmp_a06_diff"] == 0.9
    assert TN.bootstrap_numbers([dict(rows[2], p_value="0.0123", p_holm="0.05")])["bs_cmp_a06_ph"] == "0.050"


def test_lattice_numbers_means_maxima_and_exceedances():
    def r(m, pl, ac, found, fc, pfa):
        return dict(tier="record", method=m, alpha_c=str(ac), planner=pl, feasible_rate="1.0", pr_found=str(found), pr_found_and_coll=str(fc), pfa_roi=str(pfa))
    lat = [r(m, "lattice", ac, 0.5, fc, 0.6) for m in ("global_H", "corridor_K", "corridor_KG") for ac in (0.1, 0.2) for fc in (0.01, 0.03)]
    lat.append(r("corridor_K", "lattice", 0.1, 0.5, 0.12, 0.6))                         # one network above alpha_c = 0.10
    ast = [r(m, "astar", 0.1, 0.4, 0.02, 0.7) for m in ("global_H", "corridor_K", "corridor_KG")]
    o = TN.lattice_numbers(lat, ast)
    assert o["lt_H_a_found"] == 0.4 and abs(float(o["lt_K_l_fc"]) - (0.01 + 0.03 + 0.12) / 3) < 1e-3
    assert o["lt_fcmax"] == "0.120" and o["lt_over"] == 1


def test_unseen10_numbers_use_the_pool_alpha_and_rule():
    def r(pool, rule, ratio, pfa, a="0.12", feas="1"):
        return dict(pool=pool, variant=rule, alpha=a, loss_ratio=str(ratio), pfa=str(pfa), feasible=feas)
    rows = [r("unseen_10", "crc_drive", 0.2, 0.3), r("unseen_10", "crc_drive", 0.4, 0.5), r("unseen_10", "crc_drive", 1.2, 0.1, feas="0"),
            r("unseen_10", "crc_frame", 0.9, 0.2), r("unseen_15", "crc_drive", 9.0, 0.9), r("unseen_10", "crc_drive", 9.0, 0.9, a="0.08")]
    o = TN.unseen10_numbers(rows)
    assert o["u10_drive_nets"] == 3 and abs(o["u10_drive_m"] - 0.6) < 1e-12 and o["u10_drive_max"] == 1.2 and o["u10_drive_over"] == 1
    assert abs(o["u10_drive_pfa"] - 0.3) < 1e-12 and abs(o["u10_drive_feas"] - 2 / 3) < 1e-12 and o["u10_frame_nets"] == 1 and o["u10_frame_m"] == 0.9


def test_cluster_numbers_differences_to_the_centre():
    def r(v, own, ref, pfa):
        return dict(variant=v, own_ratio=str(own), ref_ratio=str(ref), pfa=str(pfa))
    rows = [r("centre", 0.4, 0.4, 0.20), r("centre", 0.6, 0.6, 0.30), r("kappa0", 0.5, 0.6, 0.27), r("kappa0", 0.7, 0.8, 0.33), r("cmin4", 1.1, 0.5, 0.20), r("cmin4", 1.3, 0.5, 0.21)]
    o = TN.cluster_numbers(rows)
    assert abs(o["cl_centre_own"] - 0.5) < 1e-12 and abs(o["cl_kappa0_ref"] - 0.7) < 1e-12 and o["cl_kappa0_ownmax"] == 0.7 and o["cl_cmin4_nets"] == 2
    assert o["cl_dpfa_max"] == "0.050" and o["cl_own_over"] == 1 and abs(o["cl_ref_max"] - 0.7) < 1e-12   # |0.30 - 0.25| = 0.05 for kappa0


def test_vehicle_unit_numbers_one_count_per_tier():
    def r(tier, n, v="V4"):
        return dict(variant=v, tier=tier, n_veh_units=str(n))
    rows = [r("record", 15), r("record", 15), r("sub15", 39), r("sub10", 46), r("record", "", v="V3a")]
    assert TN.vehicle_unit_numbers(rows) == {"veh_i_rec": 15, "veh_i_s15": 39, "veh_i_s10": 46}
    import pytest
    with pytest.raises(AssertionError):
        TN.vehicle_unit_numbers(rows + [r("record", 14)])


def test_acf_numbers_means_and_smallest_lag():
    rows = []
    for run, shift in (("a", 0.0), ("b", 0.2)):
        for al in ("0.04", "0.08"):
            for lag in range(0, 31):
                w = max(0.6 - 0.05 * lag, -0.1) + shift
                rows.append(dict(run=run, alpha=al, lag=str(lag), acf_within=str(w), acf_global=str(w + 0.3)))
    o = TN.acf_numbers(rows)
    # within(lag) mean over the two runs = max(0.6 - 0.05 lag, -0.1) + 0.1; at lag 5 this is 0.45
    assert o["acfw04_5"] == "0.45" and o["acfg08_5"] == "0.75" and o["acf_runs"] == 2
    assert o["acf_gmin"] == 12 and o["acfw08_13"] == "0.05"      # mean within = 0.6 - 0.05 lag + 0.1: 0.10 at lag 12 (first lag at most 0.10), 0.05 at lag 13
