"""Write numbers_spec_supp.yaml: macro entries of the supplement tables (full range and validation sweeps).

Purpose : say which result files and rows feed each cell of the supplement tables.
Input   : none. Full range: results/registered/full_tn2_summary_*.csv (registered run, test split, 0-103 m).
          Sweeps: results/pilots_20261224/tn6_offline_val_summary_*.csv and tn6_online_crossday_val_*.csv (validation data only, by design).
Output  : numbers_spec_supp.yaml (a spec for make_numbers.py).
Run     : python gen_supp_spec.py
"""
import yaml

FULL = "results/registered/full_tn2_summary_*.csv"
OFF = "results/pilots_20261224/tn6_offline_val_summary_*.csv"
ON = "results/pilots_20261224/tn6_online_crossday_val_*.csv"
OSW = "results/pilots_20261224/os_cfar_vs_v1_val_fp32_20261224_100500.csv"   # validation sweep of the OS-CFAR baseline (five networks)
OSCFAR = {"v1": "V1", "reg": "os_cfar_logit", "q50": "os_cfar_logit_g2_r6_q0.5", "q90": "os_cfar_logit_g2_r6_q0.9",
          "r4": "os_cfar_logit_g2_r4_q0.75", "r10": "os_cfar_logit_g2_r10_q0.75"}
VARIANTS = ["V0", "V1", "V2", "V3a", "V3b", "V4"]
SWEEP = {"mu0": "s_mu_0", "mu25": "s_mu_0.25", "mu50": "V3a", "mu75": "s_mu_0.75", "r15": "s_r0_15", "r25": "V3a", "r40": "s_r0_40",
         "b0": "s_beta_0", "b50": "V3a", "b1": "s_beta_1", "c1": "s_cmin_1", "c2": "V3a", "c4": "s_cmin_4"}
ONLINE = {"eta01": "eta=0.01", "eta02": "centre", "eta05": "eta=0.05", "grid400": "centre", "grid1600": "grid_size=1600", "grid6400": "grid_size=6400"}


def entries():
    out = []
    for v in VARIANTS:
        for c, (tier, alpha) in {"R": ("record", 0.08), "S": ("sub15", 0.04)}.items():
            for m, col in (("veh", "veh_miss_pooled"), ("pfa", "pfa_roi"), ("pm", "pm_roi")):
                where = dict(variant=v, tier=tier, alpha=alpha, alpha_veh=0.10 if v == "V4" else "")
                e = dict(name=f"fr_{v}_{c}_{m}", csv=FULL, where=where, column=col, agg="mean", fmt="{:.2f}", stage="registered")
                if m == "pm":
                    e["divide_by"] = "alpha"
                out.append(e)
    for k, v in SWEEP.items():
        for m, col in (("pfa", "pfa_roi"), ("veh", "veh_miss_pooled")):
            out.append(dict(name=f"sw_{k}_{m}", csv=OFF, where=dict(variant=v, tier="record", alpha=0.08, alpha_veh=""), column=col, agg="mean",
                            fmt="{:.2f}", stage="registered"))
    for k, setting in ONLINE.items():
        for m, col in (("pfa", "pfa"), ("loss", "ratio_clean")):
            out.append(dict(name=f"on_{k}_{m}", csv=ON, where=dict(method="aci_unclipped_d40", alpha=0.08, setting=setting), column=col, agg="mean",
                            fmt="{:.2f}", stage="registered"))
    for k, v in OSCFAR.items():
        out.append(dict(name=f"osw_{k}", csv=OSW, where=dict(variant=v, tier="record", alpha=0.08), column="pfa_roi", agg="mean",
                        fmt="{:.2f}", stage="registered"))
    return out


def main():
    yaml.safe_dump(entries(), open("numbers_spec_supp.yaml", "w"), sort_keys=False)  # overwrite-ok: regenerated spec
    print(len(entries()), "entries")


if __name__ == "__main__":
    main()
