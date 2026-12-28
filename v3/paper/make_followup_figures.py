"""Figures of the follow-up analyses (addendum B35): edge cells on several frames, and the weather policies per drive with the step-size trade-off.

Purpose : fig_edge_cells   occupied cells, front-edge cells (first K_e occupied cells of each azimuth column, counted from the sensor outward) and the
                           edge cells kept by the cluster rule, for the frames chosen by a rule fixed before viewing (RADIal and Boreas).
          fig_weather_drives  (a) loss over alpha of the static threshold, the feature trigger and delayed online control for each weather drive
                           (mean over seeds); (b) mean loss over alpha against mean PFA for the static threshold and for the online rule at five step sizes.
Input   : results/addenda/b35_edge_cells_*.csv and .json (export_edge_cells.py), results/registered/g3_rows_*.csv, results/addenda/b35_eta_rows_*.csv.
          fig_weather_drives_col  panel (a) alone at one-column width, for the main text.
Output  : figures/fig_edge_cells.pdf, figures/fig_weather_drives.pdf and figures/fig_weather_drives_col.pdf.
Run     : /usr/bin/python3 make_followup_figures.py [--root ..] [--out figures]
Note    : data extraction is separate from plotting so that it can be tested without matplotlib.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

SHAPES = {"RADIal": (256, 224), "Boreas": (128, 224)}
RANGE_MAX = {"RADIal": 103.0, "Boreas": 50.0}
BLIND_M = 9.0                                   # the RADIal annotation marks the first 9 m occupied by convention
POLICIES = (("static", "Static"), ("trigger_Dt_rho2.0", "Feature trigger"), ("aci_unclipped_d40", "Online ($\\eta=0.02$)"))


def last(root, pattern):
    hits = sorted(glob.glob(os.path.join(root, pattern)))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[-1]


# ----------------------------------------------------------------------------- data extraction (no matplotlib)
def masks_from_runs(rows, dataset, frame):
    """Boolean maps (occupied, edge, kept) of a frame from the run-length rows of export_edge_cells.py."""
    out = {k: np.zeros(SHAPES[dataset], bool) for k in ("occ", "edge", "kept")}
    for r in rows:
        if r["dataset"] == dataset and r["frame"] == frame:
            out[r["kind"]][int(r["row_start"]):int(r["row_end"]) + 1, int(r["col"])] = True
    return out


def per_drive(rows, methods, alpha=0.08, pool="clear_15"):
    """{method: {drive: (mean ratio_clean over seeds, mean pfa over seeds)}} from g3 rows."""
    acc = {}
    for r in rows:
        if r["pool"] == pool and abs(float(r["alpha"]) - alpha) < 1e-9 and r["method"] in methods:
            acc.setdefault((r["method"], r["drive"]), []).append((float(r["ratio_clean"]), float(r["pfa"])))
    out = {}
    for (m, d), v in acc.items():
        out.setdefault(m, {})[d] = tuple(np.mean(np.array(v), axis=0))
    return out


def sorted_series(table):
    """(drives sorted by the static loss, {method: [mean loss over alpha of that method on each drive in that order]})."""
    drives = sorted(table["static"], key=lambda d: table["static"][d][0])
    return drives, {m: [table[m][d][0] for d in drives] for m, _ in POLICIES}


def eta_points(rows):
    """[(setting, mean over drives of the per-drive mean loss over alpha, same for PFA)] in the order static, then increasing eta."""
    acc = {}
    for r in rows:
        acc.setdefault(r["setting"], {}).setdefault(r["drive"], []).append((float(r["ratio_clean"]), float(r["pfa"])))
    out = []
    for s in sorted(acc, key=lambda x: (x != "static", float(x.split("_")[1]) if x != "static" else 0.0)):
        per = [np.mean(np.array(v), axis=0) for v in acc[s].values()]
        m = np.mean(np.array(per), axis=0)
        out.append((s, float(m[0]), float(m[1])))
    return out


# ----------------------------------------------------------------------------- plotting
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    return plt


def plot_edge(rows, infos, path):
    """Two rows of panels (RADIal, Boreas): occupied cells in gray, edge cells as colored points (blue: kept, red: dropped by c_min)."""
    plt = _plt()
    by = {}
    for i in infos:
        by.setdefault(i["dataset"], []).append(i)
    fig, axes = plt.subplots(len(by), max(len(v) for v in by.values()), figsize=(7.16, 2.6 * len(by)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r_i, (ds, lst) in enumerate(by.items()):
        h, w = SHAPES[ds]
        for c_i, info in enumerate(lst):
            ax = axes[r_i][c_i]
            ax.axis("on")
            m = masks_from_runs(rows, ds, info["frame"])
            ax.imshow(np.where(m["occ"], 1, 0), origin="lower", cmap="Greys", vmin=0, vmax=2.2, aspect="auto", interpolation="antialiased",
                      extent=[-0.5, w - 0.5, 0, RANGE_MAX[ds]])
            for mask, col in ((m["edge"] & ~m["kept"], "#d62728"), (m["kept"], "#1f77b4")):
                rr, cc = np.nonzero(mask)
                ax.scatter(cc, (rr + 0.5) * RANGE_MAX[ds] / h, s=1.2, c=col, marker="s", linewidths=0)
            if ds == "RADIal":
                ax.axhspan(0, BLIND_M, facecolor="none", edgecolor="k", hatch="////", linewidth=0.0, alpha=0.35)
            ax.set_title(f"{info['edge_cells']} edge cells, {info['clusters_ge_cmin']}/{info['clusters']} clusters", fontsize=5.5)
            ax.set_ylim(0, 55 if ds == "RADIal" else 50)
            ax.set_xticks([])
            if c_i == 0:
                ax.set_ylabel(f"{ds}: range (m)")
            else:
                ax.set_yticks([])
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#e0e0e0", ec="k", lw=0.3), plt.Line2D([], [], marker="s", ls="", color="#1f77b4", ms=3),
                        plt.Line2D([], [], marker="s", ls="", color="#d62728", ms=3), plt.Rectangle((0, 0), 1, 1, fc="none", ec="k", hatch="////", lw=0.3)],
               labels=["occupied", "edge cell kept ($|\\mathcal{C}|\\geq c_{\\min}$)", "edge cell dropped", "first 9 m (labeled occupied by convention)"],
               loc="lower center", ncol=4, fontsize=6, frameon=False)
    fig.subplots_adjust(bottom=0.1, wspace=0.08, hspace=0.25, left=0.08, right=0.99, top=0.95)
    fig.savefig(path)
    plt.close(fig)


def plot_weather(table, points, path):
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
    drives = sorted(table["static"], key=lambda d: table["static"][d][0])
    x = np.arange(len(drives))
    for (m, label), mk, col in zip(POLICIES, ("o", "s", "^"), ("#7f7f7f", "#ff7f0e", "#1f77b4")):
        a.plot(x, [table[m][d][0] for d in drives], mk, ms=3.2, color=col, label=label, linestyle="none")
    a.axhline(1.0, color="k", lw=0.6, ls="--")
    a.set_yscale("log")
    a.set_xticks(x)
    a.set_xticklabels([d[-11:] for d in drives], rotation=70, fontsize=5)
    a.set_ylabel("loss$/\\alpha$ (mean over seeds)")
    a.set_title("(a) each weather drive, sorted by the static loss", fontsize=7)
    a.legend(fontsize=6, frameon=False)
    for n_pt, (s, loss, pfa) in enumerate(points):
        b.plot(pfa, loss, "o" if s != "static" else "s", ms=4, color="#1f77b4" if s != "static" else "#7f7f7f")
        b.annotate("static" if s == "static" else s.split("_")[1], (pfa, loss), textcoords="offset points", xytext=(3, 3 + 7 * (n_pt % 3 == 2) - 7 * (n_pt % 3 == 1)), fontsize=6)
    b.axhline(1.0, color="k", lw=0.6, ls="--")
    b.set_xlabel("$P_{\\mathrm{FA}}$ (mean over drives)")
    b.set_ylabel("loss$/\\alpha$ (mean over drives)")
    b.set_title("(b) online step size $\\eta$", fontsize=7)
    fig.subplots_adjust(bottom=0.27, wspace=0.28, left=0.07, right=0.99, top=0.88)
    fig.savefig(path)
    plt.close(fig)


def plot_weather_column(table, path):
    """One-column version of panel (a): loss over alpha of the three policies on every weather drive, drives sorted by the static loss."""
    plt = _plt()
    drives, series = sorted_series(table)
    x = np.arange(1, len(drives) + 1)
    fig, a = plt.subplots(figsize=(3.45, 1.9))
    for (m, label), mk, col in zip(POLICIES, ("o", "s", "^"), ("#7f7f7f", "#ff7f0e", "#1f77b4")):
        a.plot(x, series[m], mk, ms=3.2, color=col, label=label, linestyle="none")
    a.axhline(1.0, color="k", lw=0.6, ls="--")
    a.set_yscale("log")
    a.set_xticks(x)
    a.set_xlim(0.4, len(drives) + 0.6)
    a.set_xlabel("weather drive, sorted by the static loss")
    a.set_ylabel("loss$/\\alpha$")
    a.legend(fontsize=6, frameon=False, loc="upper left")
    fig.subplots_adjust(bottom=0.2, left=0.13, right=0.99, top=0.97)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    a = ap.parse_args()
    edge = last(a.root, "results/addenda/b35_edge_cells_*.csv")
    rows = list(csv.DictReader(open(edge)))
    infos = json.load(open(edge[:-4] + ".json"))
    plot_edge(rows, infos, os.path.join(a.out, "fig_edge_cells.pdf"))
    g3 = list(csv.DictReader(open(last(a.root, "results/registered/g3_rows_*.csv"))))
    table = per_drive(g3, [m for m, _ in POLICIES])
    pts = eta_points(list(csv.DictReader(open(last(a.root, "results/addenda/b35_eta_rows_*.csv")))))
    plot_weather(table, pts, os.path.join(a.out, "fig_weather_drives.pdf"))
    plot_weather_column(table, os.path.join(a.out, "fig_weather_drives_col.pdf"))
    print("wrote fig_edge_cells.pdf, fig_weather_drives.pdf and fig_weather_drives_col.pdf to", a.out)


if __name__ == "__main__":
    main()
