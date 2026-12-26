"""Write numbers_spec_shift*.yaml: the macro entries of Table V (weather drives: policies of Section IV, alpha = 0.08).

Purpose : say which result file and rows feed each cell of Table V for the pilot and the registered stage.
Cells   : loss/alpha on the clean frames (ratio_clean), PFA, degradation rate (share of frames with threshold -inf) and
          fallback duty cycle, averaged over the rows of the file (one row per drive and policy in the registered run).
Input   : g3_boreas.py output (pilot: results/pilots_20261224/g3_dry2_crossday_val_rho_grid.csv, a crossday dry run on the
          validation drives, not a weather result; registered: results/registered/g3_rows_*.csv from registered_boreas_tn4.py, pool clear_15).
Output  : numbers_spec_shift.yaml (registered) and numbers_spec_shift_pilot.yaml (pilot).
Run     : python gen_shift_spec.py
"""
import yaml

ALPHA = 0.08
POLICIES = {
    "static": "static", "alwaysfb": "always_fb_rho2.0", "entropy": "trigger_entropy_rho2.0",
    "dt15": "trigger_Dt_rho1.5", "dt20": "trigger_Dt_rho2.0", "dt25": "trigger_Dt_rho2.5", "dt30": "trigger_Dt_rho3.0",
    "oracle": "oracle", "aciclip40": "aci_clipped_d40", "aciun0": "aci_unclipped_d0", "aciun40": "aci_unclipped_d40",
}
COLUMNS = {"loss": "ratio_clean", "pfa": "pfa", "deg": "deg_rate", "fb": "frac_fallback"}
PILOT_CSV = "results/pilots_20261224/g3_dry2_crossday_val_rho_grid.csv"
REG_CSV = "results/registered/g3_rows_*.csv"


def entries(csv, stage):
    extra = {"pool": "clear_15"} if stage == "registered" else {}      # registered rows carry the calibration pool; the pilot file has none
    return [dict(name=f"sh_{k}_{c}", csv=csv, where=dict(method=m, alpha=ALPHA, **extra), column=col, agg="mean", fmt="{:.2f}", stage=stage)
            for k, m in POLICIES.items() for c, col in COLUMNS.items()]


GROUP_POLICIES = {"static": "static", "alwaysfb": "always_fb_rho2.0", "dt20": "trigger_Dt_rho2.0",
                  "entropy": "trigger_entropy_rho2.0", "oracle": "oracle", "aciclip40": "aci_clipped_d40", "aciun0": "aci_unclipped_d0",
                  "aciun40": "aci_unclipped_d40"}
GROUPS = {"med": ("median", None), "rain": ("mean", "shift_or_rain"), "snow": ("mean", "snow"), "dark": ("mean", "low_light")}


def group_entries():
    """Loss/alpha as the median over the drive-and-seed rows and as the mean within each weather class; P_FA (shp_*) and fallback duty cycle (shf_*) as the mean within each class (registered only)."""
    out = []
    for k, m in GROUP_POLICIES.items():
        for g, (agg, cls) in GROUPS.items():
            where = dict(method=m, alpha=ALPHA, pool="clear_15", **({"weather_class": cls} if cls else {}))
            out.append(dict(name=f"shg_{k}_{g}", csv=REG_CSV, where=where, column="ratio_clean", agg=agg, fmt="{:.2f}", stage="registered"))
    for metric, key, column in (("pfa", "shp", "pfa"), ("duty cycle", "shf", "frac_fallback")):
        for k, m in GROUP_POLICIES.items():
            for g, (agg, cls) in GROUPS.items():
                if cls is None:
                    continue
                where = dict(method=m, alpha=ALPHA, pool="clear_15", weather_class=cls)
                out.append(dict(name=f"{key}_{k}_{g}", csv=REG_CSV, where=where, column=column, agg="mean", fmt="{:.2f}", stage="registered"))
    return out


def main():
    yaml.safe_dump(entries(REG_CSV, "registered") + group_entries(), open("numbers_spec_shift.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    yaml.safe_dump(entries(PILOT_CSV, "pilot"), open("numbers_spec_shift_pilot.yaml", "w"), sort_keys=False)
    print(2 * len(entries(REG_CSV, "registered")), "entries written")


if __name__ == "__main__":
    main()
