"""Write numbers_spec_ablation*.yaml: the macro entries of Table IV (ablation V0 to V4 on RADIal, 0-50 m).

Purpose : say which result file and rows feed each cell of Table IV for the pilot and the registered stage.
Cells   : vehicle miss (pooled over evaluation vehicles) and PFA, for the recordings tier at alpha 0.08 and the sub-block tier
          (g = 15) at alpha 0.04; V4 at the vehicle target alpha_veh = 0.10.
Input   : tn2 summary files (pilot: results/pilots_20261224/tn2_val_summary_*.csv; registered: results/registered/tn2_summary_*.csv).
Output  : numbers_spec_ablation.yaml (registered) and numbers_spec_ablation_pilot.yaml (pilot).
Run     : python gen_ablation_spec.py
"""
import yaml

VARIANTS = ["V0", "V1", "V2", "V3a", "V3b", "V4"]
CELLS = {"R": ("record", 0.08), "S": ("sub15", 0.04)}
METRICS = {"veh": "veh_miss_pooled", "pfa": "pfa_roi"}
ALPHA_VEH = 0.10
PILOT_CSV = "results/pilots_20261224/tn2_val_summary_*.csv"
REG_CSV = "results/registered/tn2_summary_*.csv"


def entries(csv, stage):
    out = []
    for v in VARIANTS:
        for c, (tier, alpha) in CELLS.items():
            for m, col in METRICS.items():
                where = dict(variant=v, tier=tier, alpha=alpha, alpha_veh=ALPHA_VEH if v == "V4" else "")
                out.append(dict(name=f"abl_{v}_{c}_{m}", csv=csv, where=where, column=col, agg="mean", fmt="{:.2f}", stage=stage))
    return out


def per_recording(csv, stage):
    """Vehicle miss as the mean over recordings of the per-recording miss (the unit of the guarantee), recordings tier at alpha 0.08."""
    out = []
    for v in VARIANTS:
        where = dict(variant=v, tier="record", alpha=0.08, alpha_veh=ALPHA_VEH if v == "V4" else "")
        out.append(dict(name=f"abl_{v}_R_vehu", csv=csv, where=where, column="veh_miss_unit", agg="mean", fmt="{:.2f}", stage=stage))
    return out


def nearzone(stage):
    """Vehicle miss and PFA of the recording tier at alpha 0.08 when the zone close to the vehicle is outside the ROI (post-hoc analysis)."""
    out = []
    for v in VARIANTS:
        for m, col in METRICS.items():
            where = dict(variant=v, tier="record", alpha=0.08, alpha_veh=ALPHA_VEH if v == "V4" else "")
            out.append(dict(name=f"abl_{v}_N_{m}", csv="results/addenda/nearzone_tn2_summary_*.csv", where=where, column=col, agg="mean",
                            fmt="{:.2f}", stage=stage))
    return out


def main():
    yaml.safe_dump(entries(REG_CSV, "registered") + per_recording(REG_CSV, "registered") + nearzone("registered"), open("numbers_spec_ablation.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    yaml.safe_dump(entries(PILOT_CSV, "pilot") + per_recording(PILOT_CSV, "pilot"), open("numbers_spec_ablation_pilot.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec file
    print(2 * len(entries(REG_CSV, "registered")), "entries written")


if __name__ == "__main__":
    main()
