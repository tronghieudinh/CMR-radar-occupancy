"""Build the figures of the manuscript from result CSV files.

Purpose : figures are generated, not drawn by hand. Each data figure reads the same result files as the tables.
Stages  : --stage pilot reads the validation pilots and writes figures_pilot/ with a "PILOT" mark on the axes (preview only);
          --stage registered reads results/registered/ and writes figures/. The system diagram (no data) and the Monte Carlo
          figure of the supplement (simulation results, no test data) are written to figures/ in both stages.
Figures : fig_system        schematic of the method (Fig. 1)
          fig_pareto        PFA against vehicle miss for the variants V0-V4 (TN2)
          fig_shift         loss over alpha against fallback duty for the policies of Section IV (TN4)
          fig_plan          path found against Pr{Found and Coll} for the planning methods (TN5)
          fig_mc            sub-block bound against the Monte Carlo excess (supplement)
Input   : the CSV files named in SOURCES (globs relative to --root; the last match in sorted order is used).
Run     : /usr/bin/python3 make_figures.py --stage pilot [--root ..] [--only fig_pareto]
Note    : data extraction is separate from plotting so the extraction can be tested without matplotlib.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_numbers as M  # noqa: E402

SOURCES = {
    "pareto": {"pilot": "results/pilots_20261224/tn2_val_summary_*.csv", "registered": "results/registered/tn2_summary_*.csv"},
    "shift": {"pilot": "results/pilots_20261224/g3_dry2_crossday_val_rho_grid.csv", "registered": "results/registered/g3_rows_*.csv"},
    "plan": {"pilot": "results/pilots_20261224/g4_x0_9_D25_W3.csv", "registered": "results/registered/g4_x0_9_D25_W3_summary_*.csv"},
    "mc": {"pilot": "results/sim_20261224_022047/tn3_mixing.csv", "registered": "results/sim_20261224_022047/tn3_mixing.csv"},
}


def load(kind, stage, root):
    return M.read_rows(M.pick_csv(SOURCES[kind][stage], root))


def mean_by(rows, keys, col):
    """Mean of `col` over the rows sharing the values of `keys`; returns {key tuple: mean}."""
    acc = {}
    for r in rows:
        v = M._num(r.get(col))
        if v is not None and not np.isnan(v):
            acc.setdefault(tuple(r.get(k, "") for k in keys), []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ----------------------------------------------------------------------------- data extraction (no matplotlib)
def pareto_points(rows, tier="record"):
    """{variant label: [(alpha, pfa, vehicle miss), ...]} sorted by alpha; V4 uses the vehicle target 0.10."""
    out = {}
    for v in ("V0", "V1", "V2", "V3a", "V3b", "V4"):
        sel = [r for r in rows if r["variant"] == v and r["tier"] == tier and (v != "V4" or abs(float(r["alpha_veh"] or 0) - 0.10) < 1e-9)]
        pfa = mean_by(sel, ("alpha",), "pfa_roi")
        veh = mean_by(sel, ("alpha",), "veh_miss_pooled")
        out[v] = sorted((float(a[0]), pfa[a], veh[a]) for a in pfa if a in veh)
    return out


def shift_points(rows, alpha=0.08):
    """{policy: (fallback duty, loss/alpha, pfa)} at the target alpha; policies as named by g3_boreas."""
    sel = [r for r in rows if abs(float(r["alpha"]) - alpha) < 1e-9]
    fb, loss, pfa = (mean_by(sel, ("method",), c) for c in ("frac_fallback", "ratio_clean", "pfa"))
    return {k[0]: (fb[k], loss[k], pfa[k]) for k in loss if k in fb and k in pfa}


def plan_points(rows, tier="record", alpha_c=0.10, planner="astar"):
    """{method: (path found, Pr{Found and Coll})}."""
    sel = [r for r in rows if r["tier"] == tier and abs(float(r["alpha_c"]) - alpha_c) < 1e-9 and r["planner"] == planner]
    f, fc = mean_by(sel, ("method",), "pr_found"), mean_by(sel, ("method",), "pr_found_and_coll")
    return {k[0]: (f[k], fc[k]) for k in f if k in fc}


def mc_points(rows, alpha=0.04):
    """{lambda: [(g, excess, bound)]} for the sub-block Monte Carlo; bound is capped at 1 for display."""
    out = {}
    for r in rows:
        if abs(float(r["alpha"]) - alpha) < 1e-9:
            out.setdefault(float(r["lam"]), []).append((float(r["g"]), float(r["excess"]), min(float(r["bound"]), 1.0)))
    return {k: sorted(v) for k, v in out.items()}


def mc_curves(rows):
    """Monte Carlo summary for the two-panel figure: ({alpha: [(g, mean excess, min excess, max excess)]} over lambda,
    {lambda: [(g, bound)]} at the smallest alpha, bound not capped)."""
    gs = sorted({float(r["g"]) for r in rows})
    exc = {}
    for a in sorted({float(r["alpha"]) for r in rows}):
        for g in gs:
            v = [float(r["excess"]) for r in rows if abs(float(r["alpha"]) - a) < 1e-9 and float(r["g"]) == g]
            if v:
                exc.setdefault(a, []).append((g, float(np.mean(v)), min(v), max(v)))
    a0 = min(exc)
    bnd = {}
    for r in rows:
        if abs(float(r["alpha"]) - a0) < 1e-9:
            bnd.setdefault(float(r["lam"]), []).append((float(r["g"]), float(r["bound"])))
    return exc, {k: sorted(v) for k, v in bnd.items()}


# ----------------------------------------------------------------------------- plotting
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "lines.linewidth": 0.9,
                         "figure.figsize": (3.45, 2.1), "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _mark(ax, stage):
    if stage == "pilot":
        ax.text(0.5, 0.5, "PILOT (validation, not a result)", transform=ax.transAxes, ha="center", va="center",
                fontsize=8, color="red", alpha=0.25, rotation=20)


def plot_system(path):
    plt = _plt()
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(3.45, 1.65))
    ax.set_xlim(0, 10); ax.set_ylim(1.7, 6.6); ax.axis("off")

    PAD = 0.04                                   # the drawn edge of a box lies PAD outside (x, y, w, h)

    def box(x, y, w, h, text, fc="#eef3fb"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=%g" % PAD, fc=fc, ec="#33507a", lw=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=4.8, linespacing=1.15)
        return dict(l=x - PAD, r=x + w + PAD, b=y - PAD, t=y + h + PAD, cx=x + w / 2, cy=y + h / 2)

    def arrow(x0, y0, x1, y1):                   # shrink 0: the tip and the tail lie exactly on the given points
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", lw=0.6, color="#33507a", shrinkA=0, shrinkB=0))

    def line(xs, ys):
        ax.plot(xs, ys, color="#33507a", lw=0.6, solid_capstyle="butt")

    radar = box(0.05, 4.3, 1.55, 1.7, "Radar grid\nscores $s$", "#fff7e6")
    off = box(2.35, 4.3, 3.9, 1.7, "Offline calibration\nunits: recording or sub-block\n$\\hat\\gamma_{joint}=\\min(\\hat\\gamma_{safe},\\hat\\gamma_{veh})$")
    m1 = box(2.35, 1.9, 1.6, 1.7, "Mode 1\nlabels,\ndelay $\\Delta$\nunclipped")
    m2 = box(4.65, 1.9, 1.6, 1.7, "Mode 2\nno labels\nfallback $\\alpha/\\rho$")
    cor = box(7.15, 4.3, 2.8, 1.7, "Corridor $\\mathcal{K}$\nreachability loss\nplanner ($A^*$, lattice)", "#e9f6ec")
    mask = box(7.6, 2.15, 2.35, 1.2, "Mask\n$\\{s\\geq\\gamma_t\\}$", "#e9f6ec")
    arrow(radar["r"], off["cy"], off["l"], off["cy"])
    arrow(m1["cx"], off["b"], m1["cx"], m1["t"]); arrow(m2["cx"], off["b"], m2["cx"], m2["t"])
    arrow(off["r"], off["cy"], cor["l"], off["cy"]); ax.text((off["r"] + cor["l"]) / 2, off["cy"] + 0.25, "$\\gamma_K$", ha="center", fontsize=4.8, color="#33507a")
    arrow(m1["r"], m1["cy"], m2["l"], m1["cy"]); ax.text((m1["r"] + m2["l"]) / 2, m1["cy"] + 0.15, "min", ha="center", fontsize=4.2, color="#33507a")
    arrow(m2["r"], m2["cy"], mask["l"], mask["cy"])
    xs = (off["r"] + cor["l"]) / 2                # static path: the offline threshold alone gives the mask
    line([off["r"], xs, xs], [4.6, 4.6, mask["cy"]])
    ytop = 6.5                                    # the scores reach the planner directly; its threshold gamma_K is its own
    line([radar["cx"], radar["cx"]], [radar["t"], ytop]); line([radar["cx"], cor["cx"]], [ytop, ytop])
    arrow(cor["cx"], ytop, cor["cx"], cor["t"])
    fig.savefig(path, bbox_inches="tight", dpi=300); plt.close(fig)


def plot_pareto(points, path, stage):
    """PFA against vehicle miss. V3b is dropped when it equals V3a (the cluster term cancels on RADIal); V0 and V2 are drawn faint,
    and every point of V3a carries its target alpha."""
    plt = _plt()
    fig, ax = plt.subplots()
    style = {"V0": ("o", 4, "none", "-", 0.45), "V1": ("s", 5, "full", "-", 1.0), "V2": ("D", 3.5, "none", "--", 0.45),
             "V3a": ("^", 6, "full", "-", 1.0), "V3b": ("v", 3.5, "none", "--", 1.0), "V4": ("P", 5.5, "full", "-", 1.0)}
    same = points.get("V3a") and points.get("V3b") and len(points["V3a"]) == len(points["V3b"]) and all(
        abs(a[1] - b[1]) < 1e-6 and abs(a[2] - b[2]) < 1e-6 for a, b in zip(points["V3a"], points["V3b"]))
    for v, pts in points.items():
        if not pts or (v == "V3b" and same):
            continue
        m, ms, fill, ls, al = style[v]
        ax.plot([p[1] for p in pts], [p[2] for p in pts], marker=m, ms=ms, fillstyle=fill, ls=ls, alpha=al, label="V3a = V3b" if v == "V3a" and same else v)
    for a_, x, y in points.get("V3a", []):
        ax.annotate(f"{a_:g}", (x, y), fontsize=5.5, xytext=(5, 3), textcoords="offset points")
    ax.set_xlabel("$P_{FA}$"); ax.set_ylabel("vehicle miss")
    ax.legend(ncol=3, frameon=False, fontsize=6, loc="upper right", title="labels: target $\\alpha$ of V3a", title_fontsize=5.5)
    _mark(ax, stage); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_shift(points, path, stage):
    """Loss over alpha against the fallback duty cycle: one marker per policy family, rho_safe written at the two ends of each line,
    legend below the axes."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    groups = [("trigger (features)", "trigger_Dt_rho", "tab:blue", "o", 6), ("trigger (entropy)", "trigger_entropy_rho", "tab:orange", "s", -6),
              ("always on", "always_fb_rho", "tab:green", "^", -6)]
    for lab, prefix, col, mk, dx in groups:
        pts = sorted((float(k.split("rho")[1]), v) for k, v in points.items() if k.startswith(prefix))
        if not pts:
            continue
        xs, ys = [q[1][0] for q in pts], [q[1][1] for q in pts]
        ax.plot(xs, ys, color=col, lw=0.8, marker=mk, ms=3, label=lab)
        ha = "left" if dx > 0 else "right"
        ax.annotate(f"$\\rho$={pts[0][0]:g}", (xs[0], ys[0]), xytext=(dx, 2), textcoords="offset points", fontsize=5.5, ha=ha, color=col)
        ax.annotate(f"{pts[-1][0]:g}", (xs[-1], ys[-1]), xytext=(dx, -5), textcoords="offset points", fontsize=5.5, ha=ha, color=col)
    for name, mk, col in (("static", "s", "tab:red"), ("oracle", "*", "tab:purple")):
        if name in points:
            x, y, _ = points[name]
            ax.plot([x], [y], mk, color=col, ms=4.5 if mk == "s" else 6)
            ax.annotate(name, (x, y), xytext=(5, -2), textcoords="offset points", fontsize=6, color=col)
    ax.axhline(1.0, color="gray", lw=0.6, ls="--"); ax.text(1.04, 1.0, "target", fontsize=5.5, va="bottom", ha="right", color="gray")
    ax.set_xlim(-0.04, 1.08); ax.set_xlabel("fallback duty cycle"); ax.set_ylabel("loss / $\\alpha$ (clean frames)")
    ax.legend(frameon=False, fontsize=5.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.27), columnspacing=1.0, handlelength=1.4)
    _mark(ax, stage); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


PLAN_LABELS = {"cost_map_only": "cost map only", "fixed_g0": "fixed logit 0", "global_H": "global $H$",
               "corridor_K": "corridor $H_{\\mathcal{K}}$", "corridor_KG": "corridor $H_{\\mathcal{K},\\mathcal{T}}$", "direct_ltt": "direct LTT"}


def plot_plan(points, path, stage, alpha_c=0.10):
    """Path found against Pr{Found and Coll}; each method is named next to its marker, no legend."""
    plt = _plt()
    fig, ax = plt.subplots()
    marks = dict(zip(PLAN_LABELS, "osv^PD"))
    offs = {"cost_map_only": (-6, -3, "right"), "fixed_g0": (-6, -3, "right"), "global_H": (-6, -3, "right"), "corridor_K": (-6, 3, "right"),
            "corridor_KG": (6, 1, "left"), "direct_ltt": (-3, 9, "left")}
    for name, (x, y) in points.items():
        ax.plot([x], [y], marker=marks.get(name, "o"), ms=5, ls="")
        dx, dy, ha = offs.get(name, (5, 3, "left"))
        ax.annotate(PLAN_LABELS.get(name, name), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6, ha=ha)
    ax.axhline(alpha_c, color="gray", lw=0.6, ls="--")
    ax.text(0.0, alpha_c, "$\\alpha_c$", fontsize=6, va="bottom")
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.005, alpha_c * 1.15)
    ax.set_xlabel("share of frames with a path found"); ax.set_ylabel("$\\Pr\\{\\mathrm{Found}\\wedge\\mathrm{Coll}\\}$")
    _mark(ax, stage); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_mc(curves, path, alpha=0.04):
    """(a) realized excess against the gap, mean and range over lambda for each alpha; (b) the bound of Theorem 2 against the gap,
    one line per lambda on a log axis (zero bounds are drawn at 1e-4), with the target alpha."""
    plt = _plt()
    exc, bnd = curves
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.9))
    for (al, pts), (ls, col) in zip(sorted(exc.items()), (("-", "tab:blue"), ("--", "tab:gray"), (":", "tab:red"))):
        g = [p[0] for p in pts]
        a.fill_between(g, [p[2] for p in pts], [p[3] for p in pts], color=col, alpha=0.25, lw=0)
        a.plot(g, [p[1] for p in pts], ls, color=col, marker="o", ms=2.5, label=f"$\\alpha={al:g}$")
    a.axhline(0, color="k", lw=0.6, ls=":"); a.set_xlabel("gap $g$"); a.set_ylabel("realized excess $\\mathbb{E}[L]-\\alpha$")
    a.legend(frameon=False, fontsize=5.5, loc="lower left"); a.set_title("(a) realized, all $\\lambda$ together", fontsize=6.5)
    cm = plt.get_cmap("viridis"); lams = sorted(bnd)
    for i, lam in enumerate(lams):
        pts = bnd[lam]
        b.plot([p[0] for p in pts], [max(p[1], 1e-4) for p in pts], marker="o", ms=2, color=cm(i / max(len(lams) - 1, 1)), label=f"$\\lambda={lam:g}$")
    b.axhline(alpha, color="k", lw=0.6, ls="--"); b.text(max(p[0] for p in bnd[lams[0]]), alpha * 1.1, "$\\alpha$", fontsize=6, ha="right", va="bottom")
    b.set_yscale("log"); b.set_xlabel("gap $g$"); b.set_ylabel("bound of Theorem 2"); b.set_title("(b) the bound", fontsize=6.5)
    fig.legend(*b.get_legend_handles_labels(), frameon=False, fontsize=5.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.07), handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def newest_frame(root):
    """Prefix of the newest exported frame (`figure_frame_*.csv` with its `.json`) in results/addenda."""
    import glob
    return sorted(glob.glob(os.path.join(root, "results", "addenda", "figure_frame_*.csv")))[-1][:-4]


def read_frame(prefix):
    """Arrays of the 100 x 100 Cartesian grid from `<prefix>.csv` and `<prefix>.json` (format: v3/pipeline/audit/export_figure_frame.py)."""
    import json
    import numpy as np
    meta = json.load(open(prefix + ".json"))
    score, codes, inside = np.full((100, 100), -np.inf), np.zeros((100, 100), int), np.zeros((100, 100), bool)
    for line in open(prefix + ".csv").read().split("\n")[1:]:
        if line:
            ix, iy, s, c = line.split(",")
            score[int(ix), int(iy)], codes[int(ix), int(iy)], inside[int(ix), int(iy)] = float(s), int(c), True
    bit = lambda b: (codes & b) > 0
    return dict(score=score, inside=inside, occ=bit(1), K=bit(2), mask_logit0=bit(16), mask_joint=bit(32), mask_os_cfar=bit(64),
                mask_corridor=bit(128), path=np.array(meta["path"], int).reshape(-1, 2), meta=meta)


def plot_qualitative(prefix, path):
    """One RADIal test frame in bird's-eye view (forward up): (a) logit scores with the occupied cells of the label and the zone
    close to the vehicle, (b)-(d) the masks of logit 0, of the proposed joint threshold and of OS-CFAR, (e) the corridor, the mask
    of the goal-consistent corridor threshold and the A* path. Input: the files written by v3/pipeline/audit/export_figure_frame.py."""
    import numpy as np
    plt = _plt()
    from matplotlib.colors import ListedColormap
    d = read_frame(prefix)
    def show(ax, a, cmap, vmin, vmax):
        """Cells as colored rectangles (vector graphics: an embedded raster with few colors is drawn sheared by some PDF viewers);
        cells outside the field of view are left white."""
        z = np.ma.masked_where(~d["inside"], np.nan_to_num(a))
        return ax.pcolormesh(np.arange(-25, 25.01, 0.5), np.arange(0, 50.01, 0.5), z, cmap=cmap, vmin=vmin, vmax=vmax,
                             edgecolors="face", antialiased=False, linewidth=0.15, rasterized=False)
    fig, axs = plt.subplots(1, 5, figsize=(7.16, 1.85), sharey=True)
    titles = ["(a) scores and labels", "(b) logit 0", "(c) proposed", "(d) OS-CFAR", "(e) corridor and path"]
    occ = d["occ"].astype(float)
    # 0 free and not declared, 1 free and declared (false alarm), 2 occupied and declared (hit), 3 occupied and not declared (miss)
    mask_cmap = ListedColormap(["#ffffff", "#f2a65a", "#9ecae1", "#b2182b"], name="mask_classes")
    to_class = lambda m: np.where(d["occ"], np.where(m, 2, 3), np.where(m, 1, 0)).astype(float)
    for ax, t in zip(axs, titles):
        ax.set_title(t, fontsize=6.5); ax.set_xlabel("lateral (m)", fontsize=6); ax.tick_params(labelsize=5.5)
        ax.add_patch(plt.Rectangle((-25, 0), 50, 9, fc="#bbbbbb", ec="none", alpha=0.35, zorder=3))   # zone close to the vehicle
        ax.set_xlim(-25, 25); ax.set_ylim(0, 50)
    axs[0].set_ylabel("forward (m)", fontsize=6)
    show(axs[0], np.clip(d["score"], -8, 8), "gray_r", -8, 8)
    masks = [d["mask_logit0"], d["mask_joint"], d["mask_os_cfar"], d["mask_corridor"]]
    for ax, m in zip(axs[1:], masks):
        show(ax, to_class(m), mask_cmap, 0, 3)
    for ax in axs:                                         # occupied cells of the label: red outline on every panel
        ax.contour(np.linspace(-24.75, 24.75, 100), np.linspace(0.25, 49.75, 100), occ, levels=[0.5], colors="#d62728", linewidths=0.5)
    ax = axs[4]
    ax.add_patch(plt.Rectangle((-3, 9), 6, 16, fc="none", ec="#2ca02c", lw=0.8, zorder=4))
    p = d["path"]
    if len(p):
        ax.plot(-24.75 + 0.5 * p[:, 1], 0.25 + 0.5 * p[:, 0], color="#ff7f0e", lw=1.1, zorder=5)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=c, ec="#888888", lw=0.3, label=l) for c, l in zip(["#9ecae1", "#b2182b", "#f2a65a", "#ffffff"],
               ["occupied, declared", "occupied, missed", "free, declared (false alarm)", "free, not declared"])],
               frameon=False, fontsize=5.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.08), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "registered"], default="registered")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "figures_pilot" if a.stage == "pilot" else "figures")
    fixed = os.path.join(here, "figures")
    os.makedirs(out, exist_ok=True); os.makedirs(fixed, exist_ok=True)
    jobs = {
        "fig_system": lambda: plot_system(os.path.join(fixed, "fig_system.pdf")),
        "fig_mc": lambda: plot_mc(mc_curves(load("mc", a.stage, a.root)), os.path.join(fixed, "fig_mc.pdf")),
        "fig_pareto": lambda: plot_pareto(pareto_points(load("pareto", a.stage, a.root)), os.path.join(out, "fig_pareto.pdf"), a.stage),
        "fig_shift": lambda: plot_shift(shift_points(load("shift", a.stage, a.root)), os.path.join(out, "fig_shift.pdf"), a.stage),
        "fig_qualitative": lambda: plot_qualitative(newest_frame(a.root), os.path.join(fixed, "fig_qualitative.pdf")),
        "fig_plan": lambda: plot_plan(plan_points(load("plan", a.stage, a.root)), os.path.join(out, "fig_plan.pdf"), a.stage),
    }
    for name, fn in jobs.items():
        if a.only and name not in a.only:
            continue
        try:
            fn(); print("wrote", name)
        except (M.Missing, FileNotFoundError) as ex:
            print(f"skipped {name}: {ex}", file=sys.stderr)


if __name__ == "__main__":
    main()
