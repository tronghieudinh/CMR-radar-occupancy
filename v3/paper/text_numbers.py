"""Compute the derived numbers quoted in the prose of the manuscript from the registered result files.

Purpose : numbers that are counts, maxima, or comparisons across rows (for example "900 of 900 rows within the bound") are not cell
          values of a table, so make_numbers.py cannot select them; this script computes them and writes them as macros.
Input   : v3/results/registered/*.csv (the newest file of each pattern), --root to change the result folder.
Output  : tables/numbers_text.tex with one \\newcommand-free definition per number, \\expandafter\\def\\csname n@NAME\\endcsname{VALUE},
          the same form as numbers_v3.tex, so that \\num{NAME} works in main.tex and supplement.tex.
Run     : python3 text_numbers.py [--root ../results/registered] [--out tables/numbers_text.tex]
"""
import argparse
import csv
import glob
import os
import statistics as st


def newest(root, pattern):
    files = sorted(glob.glob(os.path.join(root, pattern)))
    if not files:
        raise FileNotFoundError(pattern)
    with open(files[-1], newline="") as f:
        return list(csv.DictReader(f))


def fl(x):
    return float(x) if x not in ("", "nan", None) else float("nan")


def tn1_numbers(rows):
    valid = [r for r in rows if "NEGATIVE" not in r["transform"]]
    neg = [r for r in rows if "NEGATIVE" in r["transform"]]
    return {"tn1_rows": len(valid), "tn1_cells": max(int(r["mask_cells_differ"]) for r in valid),
            "tn1_ties": sum(int(r["grid_ties"]) for r in valid), "tn1_neg": sum(int(r["mask_cells_differ"]) > 0 for r in neg), "tn1_negtot": len(neg)}


def tn2_numbers(rows):
    out = {}
    pick = lambda v, t, a, av=None: [r for r in rows if r["variant"] == v and r["tier"] == t and abs(fl(r["alpha"]) - a) < 1e-9   # noqa: E731
                                     and (av is None or abs(fl(r["alpha_veh"]) - av) < 1e-9)]
    for a, tag in ((0.06, "a06"), (0.08, "a08"), (0.10, "a10")):
        xs = [fl(r["pm_roi"]) / a for r in pick("V3a", "record", a)]
        if xs:
            out[f"pm_prop_{tag}_mean"], out[f"pm_prop_{tag}_max"] = st.mean(xs), max(xs)
        for v in ("V1", "V3a"):
            if pick(v, "record", a):
                out[f"veh_{v}_{tag}"] = st.mean(fl(r["veh_miss_pooled"]) for r in pick(v, "record", a))
    for av, tag in ((0.10, "v10"), (0.15, "v15"), (0.20, "v20")):
        xs = [fl(r["veh_miss_unit"]) for r in pick("V4", "record", 0.08, av) if fl(r["veh_miss_unit"]) == fl(r["veh_miss_unit"])]
        if xs:
            out[f"veh4_{tag}_mean"], out[f"veh4_{tag}_max"] = st.mean(xs), max(xs)
    ok = tot = 0
    by = {}
    for r in rows:
        if r["variant"] in ("V3a", "V4"):
            by.setdefault((r["run"], r["tier"], r["alpha"]), {}).setdefault(r["variant"], []).append(int(r["k"]))
    for d in by.values():
        if "V3a" in d and "V4" in d:
            for k4 in d["V4"]:
                tot += 1
                ok += k4 <= d["V3a"][0]
    out["tn2_p21_ok"], out["tn2_p21_total"] = ok, tot
    # P2.4: the thresholds are global per network, so the vehicle branch binds for a network when gamma_veh < gamma_safe (k of V4 below k of V3a)
    safe = {(r["run"], r["tier"], r["alpha"]): int(r["k"]) for r in rows if r["variant"] == "V3a"}
    for av, tag in (("0.1", "v10"), ("0.15", "v15"), ("0.2", "v20")):
        v4 = [(safe[(r["run"], r["tier"], r["alpha"])], int(r["k"])) for r in rows if r["variant"] == "V4" and r["tier"] == "record"
              and abs(fl(r["alpha"]) - 0.08) < 1e-9 and abs(fl(r["alpha_veh"]) - fl(av)) < 1e-9 and (r["run"], r["tier"], r["alpha"]) in safe]
        if v4:
            out[f"bind_{tag}"], out["bind_total"] = sum(k4 < ks for ks, k4 in v4), len(v4)
    return out


def tn3_numbers(rows):
    out = {}
    for rule in ("frame", "block20", "sub15", "sub10", "record"):
        for a, tag in ((0.04, "a04"), (0.08, "a08"), (0.10, "a10")):
            xs = [r for r in rows if r["rule"] == rule and abs(fl(r["alpha"]) - a) < 1e-9 and r["feasible"] == "1"]
            if xs:
                out[f"tn3_{rule}_{tag}_ratio"] = st.mean(fl(r["mean_unit_loss"]) / a for r in xs)
                out[f"tn3_{rule}_{tag}_runs"] = sum(r["run_violation"] == "1" for r in xs)
                out[f"tn3_{rule}_{tag}_n"] = len(xs)
    return out


def tn4_numbers(rows):
    out = {}
    ok = [r for r in rows if r["method"].startswith("aci_unclipped") and r["pool"] == "clear_15"]
    out["tn4_bound_rows"], out["tn4_bound_ok"] = len(ok), sum(r["within_bound"] == "1" for r in ok)
    idx = {}
    for r in rows:
        idx.setdefault((r["drive"], r["alpha"], r["pool"], r["seed"]), {})[r["method"]] = r
    for rho in ("1.5", "2.0", "2.5", "3.0"):
        pairs = [(d["trigger_Dt_rho" + rho], d["always_fb_rho" + rho]) for d in idx.values() if "trigger_Dt_rho" + rho in d and "always_fb_rho" + rho in d]
        out[f"tn4_p42_{rho.replace('.', '')}"] = sum(fl(t["pfa"]) <= fl(a["pfa"]) + 1e-9 and fl(t["ratio_clean"]) >= fl(a["ratio_clean"]) - 1e-9 for t, a in pairs)
        out["tn4_p42_total"] = max(len(pairs), out.get("tn4_p42_total", 0))
    diff = [abs(fl(d["aci_clipped_d40"]["ratio_clean"]) - fl(d["aci_unclipped_d40"]["ratio_clean"])) for d in idx.values()
            if "aci_clipped_d40" in d and "aci_unclipped_d40" in d]
    if diff:
        out["tn4_clip_maxdiff"] = max(diff)
    drives = sorted({r["drive"] for r in rows})
    better = n_gt1 = 0
    for dr in drives:
        c = [r for r in rows if r["drive"] == dr and r["alpha"] == "0.08" and r["pool"] == "clear_15"]
        sv = [fl(r["ratio_clean"]) for r in c if r["method"] == "static"]
        tv = [fl(r["ratio_clean"]) for r in c if r["method"] == "trigger_Dt_rho2.0"]
        if not sv or not tv:
            continue
        s, t = st.mean(sv), st.mean(tv)
        if s > 1:
            n_gt1 += 1; better += t < s
        if dr.endswith("2021-03-09-14-23"):
            out["tn4_silent_static"], out["tn4_silent_fb"] = s, st.mean(fl(r["frac_fallback"]) for r in c if r["method"] == "trigger_Dt_rho2.0")
    out["tn4_p45_better"], out["tn4_p45_total"] = better, n_gt1
    rain = [d for d in drives if d.endswith(("2021-06-29-18-53", "2021-06-29-20-43", "2021-07-20-17-33"))]
    ch = []
    for dr in rain:
        c = [r for r in rows if r["drive"] == dr and r["alpha"] == "0.08" and r["pool"] == "clear_15"]
        v = {m: st.mean(fl(r["ratio_clean"]) for r in c if r["method"] == m) for m in ("aci_unclipped_d0", "aci_unclipped_d40")}
        ch.append(v["aci_unclipped_d40"] - v["aci_unclipped_d0"])
    if ch:
        out["tn4_p47_min"], out["tn4_p47_max"] = min(ch), max(ch)
    return out


def tn5_numbers(rows, prefix):
    out = {}
    corridor = [r for r in rows if r["method"] in ("corridor_K", "corridor_KG") and r["feasible_rate"] != "0.0" and fl(r["feasible_rate"]) > 0]
    out[f"{prefix}_fc_max"] = max(fl(r["pr_found_and_coll"]) for r in corridor)
    out[f"{prefix}_fc_viol"] = sum(fl(r["violation_found_and_coll"]) > 0 for r in corridor)
    return out


def tn5_cells(rows, prefix):
    """Means over the networks of the recording tier at alpha_c 0.10 and 0.20 for the global, corridor, and direct-LTT rules."""
    out = {}
    names = {"global_H": "H", "corridor_K": "K", "corridor_KG": "KG", "direct_ltt": "LTT"}
    for m, short in names.items():
        for ac, tag in (("0.1", "a10"), ("0.2", "a20")):
            xs = [r for r in rows if r["method"] == m and r["tier"] == "record" and abs(fl(r["alpha_c"]) - fl(ac)) < 1e-9]
            if xs:
                out[f"{prefix}_{short}_{tag}_pfa"] = st.mean(fl(r["pfa_roi"]) for r in xs)
                out[f"{prefix}_{short}_{tag}_fc"] = st.mean(fl(r["pr_found_and_coll"]) for r in xs)
                out[f"{prefix}_{short}_{tag}_found"] = st.mean(fl(r["pr_found"]) for r in xs)
                out[f"{prefix}_{short}_{tag}_feas"] = st.mean(fl(r["feasible_rate"]) for r in xs)
    return out


def splits_numbers(split_rows, main_rows):
    """Proposed rule (V3a) on the four alternative splits (runs with split300k in the path) and the standard split (the main FFT-RadNet seed 2026):
    P_M/alpha, the safe loss over alpha (own_loss) and P_FA at the recording target 0.08, P_M/alpha and safe loss over alpha at the sub-block target 0.04, the number of units, and their mean and maximum."""
    def one(rows, tier, alpha, run_filter):
        xs = [r for r in rows if r["variant"] == "V3a" and r["tier"] == tier and abs(fl(r["alpha"]) - alpha) < 1e-9 and run_filter(r["run"])]
        return xs[0] if len(xs) == 1 else None
    runs = [("0", lambda p: "radial_runs_balanced_fp32/seed2026" in p, main_rows)] + [
        (str(k), (lambda p, k=k: f"split300{k}" in p), split_rows) for k in (1, 2, 3, 4)]
    out, pm, pm_s, own_s, own_r = {}, [], [], [], []
    for tag, flt, rows in runs:
        r = one(rows, "record", 0.08, flt)
        s_ = one(rows, "sub15", 0.04, flt)
        out[f"sp{tag}_pm_r"], out[f"sp{tag}_pfa_r"], out[f"sp{tag}_n_r"] = fl(r["pm_roi"]) / 0.08, fl(r["pfa_roi"]), int(fl(r["n_units"]))
        out[f"sp{tag}_pm_s"], out[f"sp{tag}_n_s"] = fl(s_["pm_roi"]) / 0.04, int(fl(s_["n_units"]))
        out[f"sp{tag}_own_r"], out[f"sp{tag}_own_s"] = fl(r["own_loss"]) / 0.08, fl(s_["own_loss"]) / 0.04
        pm.append(out[f"sp{tag}_pm_r"]); pm_s.append(out[f"sp{tag}_pm_s"]); own_s.append(out[f"sp{tag}_own_s"]); own_r.append(out[f"sp{tag}_own_r"])
    out["sp_own_over_s"], out["sp_own_over_r"] = sum(v > 1 for v in own_s), sum(v > 1 for v in own_r)
    out["sp_mean_own_s"], out["sp_max_own_s"], out["sp_max_own_r"] = st.mean(own_s), max(own_s), max(own_r)
    out["sp_over_r"], out["sp_over_s"] = sum(v > 1 for v in pm), sum(v > 1 for v in pm_s)
    out["sp_mean_pm_r"], out["sp_max_pm_r"], out["sp_mean_pm_s"], out["sp_max_pm_s"] = st.mean(pm), max(pm), st.mean(pm_s), max(pm_s)
    return out


def online_sweep_numbers(rows):
    """Rows of the online validation sweep: how many unclipped rows are within the Proposition 3 bound."""
    ok = [r for r in rows if r["method"].startswith("aci_unclipped")]
    return {"on_bound_rows": len(ok), "on_bound_ok": sum(r["within_bound"] == "1" for r in ok)}


def boreas_frame_numbers(rows):
    """Frame rule at alpha 0.08 in the pool without the five remnant-snow drives: held-out drives (means over seeds) and networks above the target."""
    xs = [r for r in rows if r["pool"] == "sensitivity_20" and r["variant"] == "crc_frame" and abs(fl(r["alpha"]) - 0.08) < 1e-9 and r["feasible"] == "1"]
    by = {}
    for r in xs:
        by.setdefault(r["held_out"], []).append(fl(r["loss_ratio"]))
    return {"bor_s20frame_drives_over": sum(st.mean(v) > 1 for v in by.values()), "bor_s20frame_drives": len(by),
            "bor_s20frame_nets_over": sum(fl(r["loss_ratio"]) > 1 for r in xs), "bor_s20frame_nets": len(xs)}


def gate_numbers(off_rows, on_rows):
    """P4.4: for the unclipped rule at alpha 0.08 and delay 40 on the drives of the gate-off analysis: the change of PFA when the gate is switched off
    (mean over seeds, per drive; smallest and largest) and the share of frames the gate closes (largest and smallest over the drives)."""
    sel = lambda rows, d, col: [fl(r[col]) for r in rows if r["drive"] == d and r["method"] == "aci_unclipped_d40" and r["alpha"] == "0.08"   # noqa: E731
                                and r["pool"] == "clear_15"]
    drives = sorted({r["drive"] for r in off_rows})
    d_pfa = [st.mean(sel(off_rows, d, "pfa")) - st.mean(sel(on_rows, d, "pfa")) for d in drives]
    closed = [1 - st.mean(sel(on_rows, d, "n_clean")) / st.mean(sel(on_rows, d, "n_valid")) for d in drives]
    return {"gate_dpfa_min": min(d_pfa), "gate_dpfa_max": max(d_pfa), "gate_closed_min": min(closed), "gate_closed_max": max(closed), "gate_drives": len(drives)}


def p54_numbers(rows):
    """P5.4 from the recomputed probabilities: rows, rows with Pr{Coll} above Pr{H=1}, frames with a collision but H_K = 0, largest difference to the
    registered Pr{Coll}, and the means for the corridor loss H_K at alpha_c 0.10 on recordings."""
    k = [r for r in rows if r["method"] == "corridor_K" and r["tier"] == "record" and abs(fl(r["alpha_c"]) - 0.1) < 1e-9]
    return {"p54_rows": len(rows), "p54_viol": sum(fl(r["pr_coll"]) > fl(r["pr_H"]) + 1e-12 for r in rows),
            "p54_nocover": sum(int(r["coll_without_H_K"]) for r in rows),
            "p54_match": max(abs(fl(r["pr_coll"]) - fl(r["pr_coll_registered"])) for r in rows),
            "p54_K_coll": st.mean(fl(r["pr_coll"]) for r in k), "p54_K_HK": st.mean(fl(r["pr_H_K"]) for r in k), "p54_K_H": st.mean(fl(r["pr_H"]) for r in k)}


def lastepoch_numbers(tn2_sel, tn2_last, tn3_sel, tn3_last, g4_sel, g4_last, val_loss):
    """Selected-checkpoint (s), last-epoch ten-network (l), and last-epoch nine-network (n, without the FFT-RadNet of seed 2026, whose
    last saved state is epoch 35) means for the addendum B9. Recording tier of the proposed rule, vehicle branch, unit tiers, corridor."""
    out = {}
    drop = lambda r: "fp32/seed2026" in r["run"]   # noqa: E731
    sets = {"s": (tn2_sel, tn3_sel, g4_sel, False), "l": (tn2_last, tn3_last, g4_last, False), "n": (tn2_last, tn3_last, g4_last, True)}
    for tag, (t2, t3, g4, dr) in sets.items():
        keep = (lambda rows: [r for r in rows if not drop(r)]) if dr else (lambda rows: rows)
        t2, t3, g4 = keep(t2), keep(t3), keep(g4)
        pick = lambda v, a, av="", fam="": [r for r in t2 if r["variant"] == v and r["tier"] == "record" and abs(fl(r["alpha"]) - a) < 1e-9   # noqa: E731
                                              and (v != "V4" or abs(fl(r["alpha_veh"]) - float(av or 0.10)) < 1e-9) and fam in r["run"]]
        out[f"le_own_a08_{tag}"] = st.mean(fl(r["own_loss"]) / 0.08 for r in pick("V3a", 0.08))
        out[f"le_pm10_{tag}"] = st.mean(fl(r["pm_roi"]) / 0.10 for r in pick("V3a", 0.10))
        out[f"le_pm10fft_{tag}"] = st.mean(fl(r["pm_roi"]) / 0.10 for r in pick("V3a", 0.10, fam="balanced_fp32"))
        out[f"le_pfa_a08_{tag}"] = st.mean(fl(r["pfa_roi"]) for r in pick("V3a", 0.08))
        out[f"le_pfafft_a08_{tag}"] = st.mean(fl(r["pfa_roi"]) for r in pick("V3a", 0.08, fam="balanced_fp32"))
        out[f"le_pfaunet_a08_{tag}"] = st.mean(fl(r["pfa_roi"]) for r in pick("V3a", 0.08, fam="unet_reversed"))
        out[f"le_veh4_{tag}"] = st.mean(fl(r["veh_miss_pooled"]) for r in pick("V4", 0.08))
        fr = [r for r in t3 if r["rule"] == "frame" and abs(fl(r["alpha"]) - 0.08) < 1e-9 and r["feasible"] == "1"]
        rc = [r for r in t3 if r["rule"] == "record" and abs(fl(r["alpha"]) - 0.08) < 1e-9 and r["feasible"] == "1"]
        out[f"le_frame_a08_{tag}"] = st.mean(fl(r["mean_unit_loss"]) / 0.08 for r in fr)
        out[f"le_framenets_{tag}"], out[f"le_nets_{tag}"] = sum(r["run_violation"] == "1" for r in fr), len(fr)
        out[f"le_rec_a08_{tag}"] = st.mean(fl(r["mean_unit_loss"]) / 0.08 for r in rc)
        kg = [r for r in g4 if r["tier"] == "record" and r["planner"] == "astar" and r["method"] == "corridor_KG" and abs(fl(r["alpha_c"]) - 0.10) < 1e-9]
        out[f"le_kgpfa_{tag}"] = st.mean(fl(r["pfa_roi"]) for r in kg)
        out[f"le_kgfc_max_{tag}"] = max(fl(r["pr_found_and_coll"]) for r in kg)
    pairs = viol = 0
    for r3 in [r for r in tn2_last if r["variant"] == "V3a"]:
        for r4 in [r for r in tn2_last if r["variant"] == "V4" and r["run"] == r3["run"] and r["tier"] == r3["tier"] and r["alpha"] == r3["alpha"]]:
            pairs += 1
            viol += fl(r4["pfa_roi"]) < fl(r3["pfa_roi"]) - 1e-12 or fl(r4["veh_miss_pooled"]) > fl(r3["veh_miss_pooled"]) + 1e-12
    out["le_p21_pairs"], out["le_p21_viol"] = pairs, int(viol)
    for fam, tag in (("balanced_fp32", "fft"), ("unet_reversed", "unet")):
        rows = [r for r in val_loss if fam in r["family"]]
        out[f"le_vl_{tag}_sel"] = st.mean(fl(r["val_loss_selected"]) for r in rows)
        out[f"le_vl_{tag}_last"] = st.mean(fl(r["val_loss_last"]) for r in rows)
    return out


def bootstrap_numbers(rows):
    """Intervals of the addendum B12: {bs_<rule>_<tag>_m/lo/hi/nets} for the V1 unit rules, {bs_v3a<rule>_<tag>_...} for the proposed rule,
    {bs_cmp_<tag>_diff/lo/hi/p/ph} for frame minus record (p as a string). tag = a followed by 100 alpha, e.g. a08."""
    out = {}
    tag = lambda a: f"a{int(round(fl(a) * 100)):02d}"   # noqa: E731
    pfmt = lambda p: "$<0.001$" if fl(p) < 0.001 else f"{fl(p):.3f}"   # noqa: E731
    for r in rows:
        t = tag(r["alpha"])
        if r["kind"] == "interval":
            pre = f"bs_{r['rule']}_{t}" if r["loss"] == "V1" else f"bs_v3a{r['rule']}_{t}"
            out[pre + "_m"], out[pre + "_lo"], out[pre + "_hi"] = fl(r["mean_ratio"]), fl(r["ci_low"]), fl(r["ci_high"])
            out[pre + "_nets"] = int(r["nets_above_1"])
        else:
            pre = f"bs_cmp_{t}"
            out[pre + "_diff"], out[pre + "_lo"], out[pre + "_hi"] = fl(r["mean_ratio"]), fl(r["ci_low"]), fl(r["ci_high"])
            out[pre + "_p"], out[pre + "_ph"] = pfmt(r["p_value"]), pfmt(r["p_holm"])
    return out


def lattice_numbers(lat_rows, astar_rows):
    """Means over the ten networks of the recording tier at alpha_c 0.10 for the A* and the lattice planner (path found, found and
    collision, PFA) of H, H_K, H_KT; the largest single-network Pr{Found and Coll} and the number of single networks above alpha_c
    for the corridor rules of the lattice planner at alpha_c 0.10 and 0.20."""
    out = {}
    names = {"global_H": "H", "corridor_K": "K", "corridor_KG": "KG"}
    sel = lambda rows, m, ac, pl: [r for r in rows if r["tier"] == "record" and r["method"] == m and abs(fl(r["alpha_c"]) - ac) < 1e-9   # noqa: E731
                                   and r["planner"] == pl and fl(r["feasible_rate"]) > 0]
    for m, n in names.items():
        for rows, pl, tag in ((astar_rows, "astar", "a"), (lat_rows, "lattice", "l")):
            xs = sel(rows, m, 0.10, pl)
            out[f"lt_{n}_{tag}_found"] = st.mean(fl(r["pr_found"]) for r in xs)
            out[f"lt_{n}_{tag}_fc"] = f"{st.mean(fl(r['pr_found_and_coll']) for r in xs):.3f}"   # small probabilities need three decimals
            out[f"lt_{n}_{tag}_pfa"] = st.mean(fl(r["pfa_roi"]) for r in xs)
    big, over = 0.0, 0
    for m in ("corridor_K", "corridor_KG"):
        for ac in (0.10, 0.20):
            for r in sel(lat_rows, m, ac, "lattice"):
                big = max(big, fl(r["pr_found_and_coll"]))
                over += fl(r["pr_found_and_coll"]) > ac + 1e-12
    out["lt_fcmax"], out["lt_over"] = f"{big:.3f}", int(over)
    return out


def vehicle_unit_numbers(rows):
    """Rows of the registered TN2 run (tn2_rows): the number |I| of calibration units that contain a vehicle, per unit tier
    (recordings, sub-blocks g=15, sub-blocks g=10). Every V4 row of a tier must report the same number."""
    out = {}
    for tier, tag in (("record", "rec"), ("sub15", "s15"), ("sub10", "s10")):
        vals = {int(fl(r["n_veh_units"])) for r in rows if r["variant"] == "V4" and r["tier"] == tier}
        assert len(vals) == 1, f"the vehicle-unit count of {tier} differs between rows: {sorted(vals)}"
        out[f"veh_i_{tag}"] = vals.pop()
    return out


ACF_LAGS = (1, 5, 10, 13, 15, 20, 25, 30)


def acf_numbers(rows):
    """Rows of addendum B17 (acf_within_val_*.csv: run, alpha, lag, acf_within, acf_global): means over the runs of the
    within-recording and the global autocorrelation of the frame loss at the CRC threshold, for alpha 0.04 and 0.08 at the
    lags of ACF_LAGS, and the smallest lag at which the within-recording value is at most 0.10 for both alphas."""
    out, mean = {}, {}
    for al in ("0.04", "0.08"):
        for lag in sorted({int(r["lag"]) for r in rows}):
            xs = [r for r in rows if abs(fl(r["alpha"]) - fl(al)) < 1e-9 and int(r["lag"]) == lag]
            mean[(al, lag)] = (st.mean(fl(r["acf_within"]) for r in xs), st.mean(fl(r["acf_global"]) for r in xs))
    for al in ("0.04", "0.08"):
        for lag in ACF_LAGS:
            out[f"acfw{al[-2:]}_{lag}"] = f"{mean[(al, lag)][0]:.2f}"
            out[f"acfg{al[-2:]}_{lag}"] = f"{mean[(al, lag)][1]:.2f}"
    ok = [lag for lag in sorted({k[1] for k in mean}) if all(mean[(al, lag)][0] <= 0.10 for al in ("0.04", "0.08"))]
    out["acf_gmin"] = ok[0] if ok else -1
    out["acf_runs"] = len({r["run"] for r in rows})
    return out


def unseen10_numbers(rows):
    """Rows of addendum B14 (unseen10_rows_*.csv): the drive and frame rules of the pool unseen_10 at alpha 0.12 over the networks:
    mean and largest loss over alpha, number of networks above 1, mean PFA, feasible share, number of networks."""
    out = {}
    for rule, tag in (("crc_drive", "drive"), ("crc_frame", "frame")):
        xs = [r for r in rows if r["pool"] == "unseen_10" and r["variant"] == rule and abs(fl(r["alpha"]) - 0.12) < 1e-9]
        out[f"u10_{tag}_nets"] = len(xs)
        out[f"u10_{tag}_m"] = st.mean(fl(r["loss_ratio"]) for r in xs)
        out[f"u10_{tag}_max"] = max(fl(r["loss_ratio"]) for r in xs)
        out[f"u10_{tag}_over"] = sum(fl(r["loss_ratio"]) > 1 + 1e-12 for r in xs)
        out[f"u10_{tag}_pfa"] = st.mean(fl(r["pfa"]) for r in xs)
        out[f"u10_{tag}_feas"] = st.mean(fl(r["feasible"]) for r in xs)
    return out


def cluster_numbers(rows):
    """Rows of addendum B15 (cluster_rows_*.csv, one per network and variant): per variant the means over networks of its own loss
    over alpha, of the centre loss over alpha at its threshold, and of PFA; the largest own loss of a single network; and over the
    variants the largest absolute PFA difference to the centre variant, the number of variants whose mean own loss exceeds 1, and
    the largest mean centre loss at a variant threshold."""
    out, mean = {}, {}
    for n in dict.fromkeys(r["variant"] for r in rows):
        rs = [r for r in rows if r["variant"] == n]
        mean[n] = dict(own=st.mean(fl(r["own_ratio"]) for r in rs), ref=st.mean(fl(r["ref_ratio"]) for r in rs), pfa=st.mean(fl(r["pfa"]) for r in rs))
        out[f"cl_{n}_own"], out[f"cl_{n}_ref"], out[f"cl_{n}_pfa"] = mean[n]["own"], mean[n]["ref"], mean[n]["pfa"]
        out[f"cl_{n}_ownmax"] = max(fl(r["own_ratio"]) for r in rs)
        out[f"cl_{n}_nets"] = len(rs)
    out["cl_dpfa_max"] = f"{max(abs(m['pfa'] - mean['centre']['pfa']) for m in mean.values()):.3f}"      # small differences need three decimals
    out["cl_own_over"] = sum(m["own"] > 1 for m in mean.values())
    out["cl_ref_max"] = max(m["ref"] for m in mean.values())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "registered"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "numbers_text.tex"))
    a = ap.parse_args()
    nums = {}
    nums.update(tn1_numbers(newest(a.root, "tn1_*.csv")))
    nums.update(tn2_numbers(newest(a.root, "tn2_rows_*.csv")))
    nums.update(tn3_numbers(newest(a.root, "tn3_summary_*.csv")))
    nums.update(tn4_numbers(newest(a.root, "g3_rows_*.csv")))
    nums.update(splits_numbers(newest(a.root, "splits_tn2_rows_*.csv"), newest(a.root, "tn2_rows_*.csv")))
    add = os.path.join(a.root, "..", "addenda")
    nums.update(gate_numbers(newest(add, "g3_gate_off_rows_*.csv"), newest(a.root, "g3_rows_*.csv")))
    nums.update(p54_numbers(newest(add, "p54_*.csv")))
    nums.update(boreas_frame_numbers(newest(a.root, "boreas_rows_*.csv")))
    nums.update(online_sweep_numbers(newest(os.path.join(a.root, "..", "pilots_20261224"), "tn6_online_crossday_val_*.csv")))
    nums.update(lastepoch_numbers(newest(a.root, "tn2_summary_*.csv"), newest(add, "lastepoch_radial_tn2_summary_*.csv"),
                                  newest(a.root, "tn3_summary_*.csv"), newest(add, "lastepoch_radial_tn3_tn5_tn3_summary_*.csv"),
                                  newest(a.root, "g4_x0_9_D25_W3_summary_*.csv"), newest(add, "lastepoch_radial_tn3_tn5_g4_x0_9_D25_W3_summary_*.csv"),
                                  newest(add, "lastepoch_val_loss_*.csv")))
    nums.update(bootstrap_numbers(newest(add, "b12_unit_bootstrap_*.csv")))
    nums.update(lattice_numbers(newest(add, "b11_lattice_g4_x0_9_D25_W3_summary_*.csv"), newest(a.root, "g4_x0_9_D25_W3_summary_*.csv")))
    nums.update(acf_numbers(newest(add, "acf_within_val_*.csv")))
    nums.update(vehicle_unit_numbers(newest(a.root, "tn2_rows_*.csv")))
    nums.update(unseen10_numbers(newest(add, "unseen10_rows_*.csv")))
    nums.update(cluster_numbers(newest(add, "cluster_rows_*.csv")))
    for pat, pre in (("g4_x0_9_D25_W3_summary_*.csv", "t5r"), ("g4_boreas_summary_*.csv", "t5b")):
        rows = newest(a.root, pat)
        nums.update(tn5_numbers(rows, pre))
        nums.update(tn5_cells(rows, pre))
    with open(a.out, "w") as f:  # overwrite-ok: regenerated from the result files by every build
        f.write("% generated by text_numbers.py from the registered result files; do not edit\n")
        for k, v in sorted(nums.items()):
            s = v if isinstance(v, str) else str(int(v)) if isinstance(v, int) or (isinstance(v, float) and v == int(v) and abs(v) > 5) else f"{v:.2f}"
            if s.startswith("-"):
                s = "\\mbox{$-$" + s[1:] + "}"          # a minus sign that cannot be separated from its digits at a line break
            f.write(f"\\expandafter\\def\\csname n@{k}\\endcsname{{{s}}}\n")
    print(len(nums), "text numbers written to", a.out)


if __name__ == "__main__":
    main()
