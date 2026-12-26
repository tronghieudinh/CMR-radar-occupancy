"""Write numbers_spec_latency.yaml: macro entries of the runtime table (addendum B21, results in B22).

Purpose : median, 95th and 99th percentile (ms per frame) of each timed component, read from the summary file of the run.
Input   : none; the file is v3/results/addenda/latency_*_b21_summary.csv written by v3/pipeline/audit/measure_latency.py.
Output  : numbers_spec_latency.yaml (a spec for make_numbers.py); macros lat_<component>_<med|p95|p99>.
Run     : python gen_latency_spec.py
"""
import yaml

CSV = "results/addenda/latency_*_b21_summary.csv"
COMPONENTS = ("mask", "trigger", "label_weights", "queue_step", "projection", "astar", "lattice", "added_core", "added_all",
              "unet_cpu_1thread", "unet_gpu")
STATS = {"med": "median_ms", "p95": "p95_ms", "p99": "p99_ms"}
BIG = ("unet_cpu_1thread",)                  # the CPU forward pass is about 100 ms: one decimal; the others two


def entries():
    out = []
    for comp in COMPONENTS:
        for key, column in STATS.items():
            out.append(dict(name=f"lat_{comp}_{key}", where=dict(component=comp), column=column, agg="mean",
                            fmt="{:.1f}" if comp in BIG else "{:.2f}", csv=CSV, stage="registered"))
    return out


def main():
    yaml.safe_dump(entries(), open("numbers_spec_latency.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    print(len(entries()), "entries")


if __name__ == "__main__":
    main()
