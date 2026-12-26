"""Write numbers_spec_plan*.yaml: the macro entries of Table VI (planning outcomes on RADIal, A*, corridor starting at 9 m).

Purpose : say which result file and rows feed each cell of Table VI for the pilot and the registered stage.
Cells   : share of frames with a path found (pr_found), Pr{Found and Coll}, Pr{Coll | Found}, and PFA, for the recording tier
          at alpha_c = 0.10 and the A* planner.
Input   : g4_planning.py summaries. Pilot: results/pilots_20261224/g4_x0_9_D25_W3.csv (one network, 20 splits, validation).
          Registered: results/registered/g4_x0_9_D25_W3_summary_*.csv (stopping distance 25 m, half-width 3 m).
Output  : numbers_spec_plan.yaml (registered) and numbers_spec_plan_pilot.yaml (pilot).
Run     : python gen_plan_spec.py
"""
import yaml

TIER, ALPHA_C, PLANNER = "record", 0.10, "astar"
METHODS = {"costmap": "cost_map_only", "fixed": "fixed_g0", "globalh": "global_H", "corrk": "corridor_K",
           "corrkg": "corridor_KG", "ltt": "direct_ltt"}
COLUMNS = {"found": "pr_found", "fc": "pr_found_and_coll", "cf": "pr_coll_given_found", "pfa": "pfa_roi"}
PILOT_CSV = "results/pilots_20261224/g4_x0_9_D25_W3.csv"
REG_CSV = "results/registered/g4_x0_9_D25_W3_summary_*.csv"


def entries(csv, stage):
    return [dict(name=f"plan_{k}_{c}", csv=csv, where=dict(method=m, tier=TIER, alpha_c=ALPHA_C, planner=PLANNER),
                 column=col, agg="mean", fmt="{:.3f}", stage=stage) for k, m in METHODS.items() for c, col in COLUMNS.items()]


BOREAS_CSV = "results/registered/g4_boreas_summary_*.csv"
# (name, csv, method, alpha_c, column): the cost-map and fixed-mask comparison on Boreas and the cost map at alpha_c = 0.05.
EXTRA = [("plan_costmap_b_fc", BOREAS_CSV, "cost_map_only", 0.10, "pr_found_and_coll"),
         ("plan_costmap_b_viol", BOREAS_CSV, "cost_map_only", 0.10, "violation_found_and_coll"),
         ("plan_fixed_b_fc", BOREAS_CSV, "fixed_g0", 0.10, "pr_found_and_coll"),
         ("plan_fixed_b_viol", BOREAS_CSV, "fixed_g0", 0.10, "violation_found_and_coll"),
         ("plan_costmap_r05_viol", REG_CSV, "cost_map_only", 0.05, "violation_found_and_coll")]


def extra_entries():
    return [dict(name=n, csv=c, where=dict(method=m, tier=TIER, alpha_c=a, planner=PLANNER), column=col, agg="mean",
                 fmt="{:.2f}", stage="registered") for n, c, m, a, col in EXTRA]


def main():
    yaml.safe_dump(entries(REG_CSV, "registered") + extra_entries(), open("numbers_spec_plan.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    yaml.safe_dump(entries(PILOT_CSV, "pilot"), open("numbers_spec_plan_pilot.yaml", "w"), sort_keys=False)
    print(2 * len(entries(REG_CSV, "registered")), "entries written")


if __name__ == "__main__":
    main()
