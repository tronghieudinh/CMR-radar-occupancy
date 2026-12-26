"""Check that every extra Boreas sequence was downloaded completely.

Purpose : compare the number of files on disk with the counts printed by the downloader
          (radar scans, lidar scans, calib/pose files) and with the expected sequence list.
Input   : --root folder with the sequences, --log download log, --expected text file with one
          sequence per line (default: every sequence named in the log), --out CSV path.
Output  : CSV (sequence, radar, lidar, calib, expected..., ok) and exit status 0 only if all ok.
Run     : python verify_boreas_extra_download.py --root DEST --log LOG --out verify.csv
"""
import argparse
import csv
import os
import sys

from boreas_extra_lib import count_files, parse_download_log


def verify(root, log_text, expected=None):
    counts = parse_download_log(log_text)
    names = expected if expected else sorted(counts)
    rows = []
    for s in names:
        exp = counts.get(s)
        r, l = count_files(f"{root}/{s}/radar"), count_files(f"{root}/{s}/lidar")
        c = count_files(f"{root}/{s}/calib") + count_files(f"{root}/{s}/applanix")
        ok = exp is not None and (r, l, c) == exp and r > 0 and l > 0
        rows.append(dict(sequence=s, radar=r, lidar=l, calib=c,
                         exp_radar=exp[0] if exp else "", exp_lidar=exp[1] if exp else "",
                         exp_calib=exp[2] if exp else "", ok=int(ok)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--log", nargs="+", required=True, help="download log(s); later lines win")
    ap.add_argument("--expected")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text = "\n".join(open(p, encoding="utf-8", errors="replace").read() for p in a.log)
    exp = [l.strip() for l in open(a.expected) if l.strip()] if a.expected else None
    rows = verify(a.root, text, exp)
    if os.path.exists(a.out):
        sys.exit(f"output exists: {a.out}")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r["sequence"] for r in rows if not r["ok"]]
    print(f"{len(rows) - len(bad)}/{len(rows)} sequences complete" + (f"; incomplete: {bad}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
