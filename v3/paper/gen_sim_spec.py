"""Write numbers_spec_sim.yaml: macro entries for the Monte Carlo statement of the supplement (Theorem 2 check).

Purpose : count the cells of the simulation grid that satisfy the registered checks, from the committed simulation result file.
Input   : none; the file is v3/results/sim_20261224_022047/tn3_mixing.csv (columns check_excess_le_bound_plus_3se, informative_4beta_lt_alpha).
Output  : numbers_spec_sim.yaml (a spec for make_numbers.py). The results exist already, so these entries are registered-stage.
Run     : python gen_sim_spec.py
"""
import yaml

CSV = "results/sim_20261224_022047/tn3_mixing.csv"


def entries():
    mk = lambda name, where: dict(name=name, where=where, column="alpha", agg="count", fmt="{:.0f}", csv=CSV, stage="registered")  # noqa: E731
    return [mk("mc_cells", {}), mk("mc_cells_ok", {"check_excess_le_bound_plus_3se": 1}),
            mk("mc_cells_informative", {"informative_4beta_lt_alpha": 1}),
            dict(name="mc_excess_max", where={}, column="excess", agg="max", fmt="{:.3f}", csv=CSV, stage="registered")]


def main():
    yaml.safe_dump(entries(), open("numbers_spec_sim.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    print(len(entries()), "entries")


if __name__ == "__main__":
    main()
