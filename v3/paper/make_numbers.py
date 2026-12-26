"""Build tables/numbers_*.tex: LaTeX macros with the numbers of the paper, read from the result CSV files.

Purpose : the manuscript never contains a hand-typed result. Every number is \\num{name}; this tool defines the macro
          n@name from a spec (YAML) that says which CSV, which rows, which column and which aggregation. A name that is
          not defined shows as [TBD: name] in the PDF.
Spec    : a list of entries
            name      : macro name (letters, digits, underscore)
            csv       : path or glob, relative to --root; several matches -> the last in sorted order (timestamped names)
            where     : {column: value}; numbers match with a tolerance of 1e-9, other values by string equality
            column    : numeric column to aggregate
            agg       : mean | median | min | max | sum | count | boot_lo | boot_hi   (boot_*: 95% percentile interval of the mean,
                        resampling the values of the `cluster` column first, then the rows of each cluster)
            divide_by : optional numeric column; the aggregated column is divided row by row by it before aggregating
            fmt       : Python format, default "{:.3g}"
            stage     : pilot | registered (default registered)
Output  : a .tex file with one \\expandafter\\def per number and a header that lists the stage and the CSV files used.
          Entries whose CSV is missing or whose filter matches no row are listed on stderr; with --strict they are an error.
Run     : python make_numbers.py SPEC.yaml [SPEC2.yaml ...] --stage registered --out tables/numbers_v3.tex [--root ..] [--strict]
Pilot   : --stage pilot also keeps entries of stage pilot (validation pilots, never paper results); write them to another file.
"""
import argparse
import csv
import glob
import os
import re
import sys
import time

import numpy as np
import yaml

NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


class Missing(Exception):
    pass


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def matches(row, where):
    for k, want in where.items():
        have = row.get(k)
        if have is None:
            return False
        w, h = _num(want), _num(have)
        if w is not None and h is not None and not isinstance(want, str):
            if abs(w - h) > 1e-9:
                return False
        elif str(have) != str(want):
            return False
    return True


def read_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def pick_csv(pattern, root):
    files = sorted(glob.glob(os.path.join(root, pattern)))
    if not files:
        raise Missing(f"no file for {pattern}")
    return files[-1]


def source_comment(path, root):
    """Header line for a source file; sweeps in a pilot folder are marked as validation data only."""
    rel = os.path.relpath(path, root)
    return f"%   {rel}" + ("  (validation sweep only, not a test result)" if "pilots_" in rel else "")


def aggregate(rows, entry):
    col, div, agg = entry["column"], entry.get("divide_by"), entry.get("agg", "mean")
    vals, groups = [], []
    for r in rows:
        v = _num(r.get(col))
        if v is None or np.isnan(v):
            continue
        if div:
            d = _num(r.get(div))
            if d is None or d == 0:
                continue
            v = v / d
        vals.append(v)
        groups.append(r.get(entry.get("cluster", "run"), "all"))
    if agg == "count":
        return float(len(vals))
    if not vals:
        raise Missing("no numeric value after filtering")
    v = np.array(vals)
    if agg == "mean":
        return float(v.mean())
    if agg == "median":
        return float(np.median(v))
    if agg == "min":
        return float(v.min())
    if agg == "max":
        return float(v.max())
    if agg == "sum":
        return float(v.sum())
    if agg in ("boot_lo", "boot_hi"):
        rng = np.random.default_rng(entry.get("seed", 2026))
        g = np.array(groups)
        ids = sorted(set(g))
        by = [v[g == i] for i in ids]
        means = []
        for _ in range(int(entry.get("n_boot", 2000))):
            pick = rng.integers(0, len(by), len(by))
            means.append(np.mean(np.concatenate([rng.choice(by[i], len(by[i])) for i in pick])))
        return float(np.percentile(means, 2.5 if agg == "boot_lo" else 97.5))
    raise ValueError(f"unknown agg {agg}")


def build(spec, root, stage):
    """Returns (lines, used_files, missing) for the entries allowed at `stage`."""
    allowed = {"registered"} if stage == "registered" else {"registered", "pilot"}
    lines, used, missing, seen = [], [], [], set()
    for e in spec:
        if e.get("stage", "registered") not in allowed:
            continue
        name = e["name"]
        if not NAME_RE.match(name) or name in seen:
            raise ValueError(f"bad or duplicate name {name!r}")
        seen.add(name)
        try:
            path = pick_csv(e["csv"], root)
            rows = [r for r in read_rows(path) if matches(r, e.get("where", {}))]
            if not rows:
                raise Missing("no row matches the filter")
            val = aggregate(rows, e)
        except (Missing, FileNotFoundError, KeyError) as ex:
            missing.append((name, str(ex)))
            continue
        if path not in used:
            used.append(path)
        text = e.get('fmt', '{:.3g}').format(val)
        if text.startswith("-"):
            text = "\\mbox{$-$" + text[1:] + "}"  # a true minus sign that stays with its digits, as in text_numbers.py
        lines.append(f"\\expandafter\\def\\csname n@{name}\\endcsname{{{text}}}")
    return lines, used, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", nargs="+", help="one or more spec files")
    ap.add_argument("--stage", choices=["registered", "pilot"], default="registered")
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    spec = [e for f in a.spec for e in (yaml.safe_load(open(f)) or [])]
    lines, used, missing = build(spec, a.root, a.stage)
    if missing:
        reasons = {}
        for n, why in missing:
            reasons.setdefault(why, []).append(n)
        for why, names in reasons.items():
            print(f"missing {len(names)} entries ({why}); first: {names[0]}", file=sys.stderr)
        if a.strict:
            raise SystemExit(f"{len(missing)} entries could not be built")
    head = [f"% Generated by make_numbers.py on {time.strftime('%F %T')}; stage {a.stage}; do not edit by hand.",
            "% Sources:"] + [source_comment(u, a.root) for u in used]
    with open(a.out, "w") as fh:
        fh.write("\n".join(head + lines) + "\n")
    print(f"{len(lines)} numbers written to {a.out}; {len(missing)} entries missing")


if __name__ == "__main__":
    main()
