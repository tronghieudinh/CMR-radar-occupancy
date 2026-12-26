"""Write numbers_spec_offline.yaml: the macro entries of Table III (realized PM/alpha and PFA by rule and unit tier).

Purpose : one place that says which result file and rows feed each cell of Table III, for both stages.
          Pilot entries read the validation pilots kept in v3/results/pilots_20261224; registered entries read the summary
          files that the registered runs write to v3/results/registered/ (same columns as the pilot summaries).
Output  : numbers_spec_offline.yaml (a spec for make_numbers.py).
Run     : python gen_offline_spec.py
"""
import yaml

ALPHA_VEH = 0.10                         # vehicle target of the V4 row
R_ALPHA, S_ALPHA = 0.08, 0.04            # the cell targets of the table: recordings and sub-blocks (g = 15)
# macro key -> (variant, tier of the recordings column or None, tier of the sub-block column or None, file key)
RULES = {
    "fixed": ("fixed_uncal", "none", "none", "g1g2"),
    "platt": ("fixed_platt", "none", "none", "g1g2"),
    "plugin": ("plugin", "record", "sub15", "g1g2"),
    "cfar": ("cfar", "none", "none", "g1g2"),
    "oscfar": ("os_cfar_logit", "record", "sub15", "oscfar"),
    "temp": ("temp_range_crc", "record", "sub15", "lts"),
    "lts": ("lts_crc", "record", "sub15", "lts"),
    "crcframe": ("crc_frame", None, "frame", "g1g2"),
    "crcblock": ("crc_block20", None, "block20", "g1g2"),
    "crcband": ("crc_rangebin", None, "frame", "g1g2"),
    "ltt": ("ltt_frame", None, "frame", "g1g2"),
    "prop": ("V3a", "record", "sub15", "tn2"),
    "dual": ("V4", "record", "sub15", "tn2"),                 # the dual-label rule at the vehicle target ALPHA_VEH
}
PILOT = {"g1g2": "results/pilots_20261224/g1g2_val_summary.csv",
         "oscfar": "results/pilots_20261224/g1_lts_oscfar_v1_val_4nets_*.csv",
         "lts": "results/pilots_20261224/g1_lts_oscfar_v1_val_4nets_*.csv"}
REGISTERED = {"g1g2": "results/registered/g1g2_summary_*.csv", "oscfar": "results/registered/os_cfar_summary_*.csv",
              "lts": "results/registered/lts_summary_*.csv", "tn2": "results/registered/tn2_summary_*.csv"}


def entries():
    out = []
    for key, (variant, tr, ts, fk) in RULES.items():
        for col, tier, alpha in (("R", tr, R_ALPHA), ("S", ts, S_ALPHA)):
            if tier is None:
                continue
            for metric, column, div in (("pm", "pm_roi", "alpha"), ("pfa", "pfa_roi", None)):
                where = dict(variant=variant, tier=tier, alpha=alpha, **({"alpha_veh": ALPHA_VEH} if variant == "V4" else {}))
                base = dict(name=f"off_{key}_{col}_{metric}", where=where,
                            column=column, agg="mean", fmt="{:.2f}")
                if div:
                    base["divide_by"] = div
                out.append(dict(base, csv=REGISTERED[fk], stage="registered"))
                if fk in PILOT:
                    out.append(dict(base, name=base["name"], csv=PILOT[fk], stage="pilot"))
    return out


def own_loss_entries():
    """The loss the proposed rule controls (safe loss), over alpha, for the proposed rule on recordings and sub-blocks."""
    out = []
    for col, tier, alpha in (("R", "record", R_ALPHA), ("S", "sub15", S_ALPHA)):
        out.append(dict(name=f"off_prop_{col}_own", csv=REGISTERED["tn2"], stage="registered",
                        where=dict(variant="V3a", tier=tier, alpha=alpha), column="own_loss", agg="mean", fmt="{:.2f}", divide_by="alpha"))
    return out


def three_decimal_entries():
    """Three-decimal PM/alpha and PFA of rules whose two-decimal values coincide (sub-block tier for S, recordings for R)."""
    out = []
    cells = (("crcframe", "crc_frame", "frame", S_ALPHA, "S"), ("crcband", "crc_rangebin", "frame", S_ALPHA, "S"),
             ("prop", "V3a", "sub15", S_ALPHA, "S"), ("plugin", "plugin", "sub15", S_ALPHA, "S"),
             ("temp", "temp_range_crc", "record", R_ALPHA, "R"), ("lts", "lts_crc", "record", R_ALPHA, "R"),
             ("v1", "V1", "record", R_ALPHA, "R"))
    for key, variant, tier, alpha, col in cells:
        fk = RULES[key][3] if key in RULES else "tn2"
        for metric, column, div in (("pm", "pm_roi", "alpha"), ("pfa", "pfa_roi", None)):
            e = dict(name=f"off3_{key}_{col}_{metric}", csv=REGISTERED[fk], stage="registered",
                     where=dict(variant=variant, tier=tier, alpha=alpha), column=column, agg="mean", fmt="{:.3f}")
            if div:
                e["divide_by"] = div
            out.append(e)
    return out


def main():
    # a registered and a pilot entry of one cell share the macro name; make_numbers keeps only the stages it is asked for,
    # so the pilot stage must not define a name twice: pilot entries replace the registered ones of the same cell
    ents = entries()
    by = {}
    for e in ents:
        by.setdefault(e["name"], []).append(e)
    pilot_spec = [next((x for x in v if x["stage"] == "pilot"), v[0]) for v in by.values()]
    registered_spec = [x for x in ents if x["stage"] == "registered"] + own_loss_entries() + three_decimal_entries()
    yaml.safe_dump(registered_spec, open("numbers_spec_offline.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec file
    yaml.safe_dump(pilot_spec, open("numbers_spec_offline_pilot.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec file
    print(len(registered_spec), "registered entries,", len(pilot_spec), "pilot entries")


if __name__ == "__main__":
    main()
