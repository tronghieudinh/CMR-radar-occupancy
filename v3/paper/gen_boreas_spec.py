"""Write numbers_spec_boreas.yaml: the macro entries of Table "Boreas leave-one-drive-out" (realized PM/alpha and PFA by unit).

Purpose : say which rows of the registered Boreas summary feed each cell of the table (primary endpoint: unit-tier comparison).
Input   : none (the rows are fixed here); the summary written by registered_boreas.py, v3/results/registered/boreas_summary_*.csv.
Output  : numbers_spec_boreas.yaml (a spec for make_numbers.py). There is no pilot stage: the protocol needs the registered run.
Run     : python gen_boreas_spec.py
"""
import yaml

ALPHAS = {"a08": 0.08, "a12": 0.12}
# macro key -> (pool, variant)
ROWS = {"s20frame": ("sensitivity_20", "crc_frame"), "drive": ("primary_25", "crc_drive"), "block": ("primary_25", "crc_block40"), "frame": ("primary_25", "crc_frame"),
        "logit0": ("primary_25", "fixed_logit0"), "unseen": ("unseen_15", "crc_drive"), "s20": ("sensitivity_20", "crc_drive")}
CSV = "results/registered/boreas_summary_*.csv"


def entries():
    out = []
    for key, (pool, variant) in ROWS.items():
        for tag, alpha in ALPHAS.items():
            for metric, column in (("pm", "loss_ratio"), ("pfa", "pfa")):
                out.append(dict(name=f"bor_{key}_{tag}_{metric}", where=dict(pool=pool, variant=variant, alpha=alpha), column=column,
                                agg="mean", fmt="{:.2f}", csv=CSV, stage="registered"))
    out.append(dict(name="bor_block_n", where=dict(pool="primary_25", variant="crc_block40", alpha=0.08), column="n_units", agg="mean",
                    fmt="{:.0f}", csv=CSV, stage="registered"))         # mean number of 40-frame blocks over the networks
    # alpha = 0.04 sits at the feasibility boundary (n = 24): the registered prediction P3.8 is a high share of fully masked frames
    for metric, column in (("deg", "deg_rate"), ("pfa", "pfa"), ("feas", "feasible_rate")):
        out.append(dict(name=f"bor_drive_a04_{metric}", where=dict(pool="primary_25", variant="crc_drive", alpha=0.04), column=column,
                        agg="mean", fmt="{:.2f}", csv=CSV, stage="registered"))
    return out


def main():
    yaml.safe_dump(entries(), open("numbers_spec_boreas.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    print(len(entries()), "registered entries")


if __name__ == "__main__":
    main()
