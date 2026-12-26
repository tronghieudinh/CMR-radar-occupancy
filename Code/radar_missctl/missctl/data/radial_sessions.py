"""Sensitivity split of RADIal by driving session: recordings that touch in time stay together.

Purpose: the primary splits keep every recording in one split, but successive recordings of one drive can fall
into different splits (as little as 29 s apart). This module merges recordings whose gap is at most `gap_s`
seconds into one session and assigns whole sessions to train/validation/test, so no two frames closer than
`gap_s` seconds (by the labelled extent of the recordings) are in different splits.
Inputs:
    --data     folder written by missctl.data.radial_valeo (frame_ids.txt: '<recording>_<sample id>')
    --map      configs/radial_frame_sequence_map.csv (columns sequence, index_in_sequence)
    --gap_s    merge recordings whose gap is at most this many seconds (default 60 -> 61 sessions)
    --seed     seed of the random assignment of sessions (default 2026)
Output (new files in --data, never overwritten):
    split_session.json       {"frames": {"train": [row indices], "val": [...], "test": [...]}}
    frame_ids_session.txt    '<session>_<sample id>' per row, so the pipeline's sequence expression returns the session
    meta_session.json        gap, seed, sessions with their recordings, frames per split
Recording start time comes from the name RECORD@YYYY-MM-DD_HH.MM.SS; its length is the highest labelled frame index
divided by 25 frames per second (a lower bound of the true length, so real gaps may be shorter than computed).
Run:  python -m missctl.data.radial_sessions --data D --map M [--gap_s 60] [--seed 2026]
"""
import argparse
import collections
import csv
import datetime as dt
import json
import os
import re

from missctl.data import radial_split, radial_valeo

FRAME_RATE = 25.0
_NAME = re.compile(r"^RECORD@(\d{4}-\d\d-\d\d)_(\d\d)\.(\d\d)\.(\d\d)$")


def recording_start(name):
    """datetime of the recording named RECORD@YYYY-MM-DD_HH.MM.SS."""
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"not a recording name: {name}")
    return dt.datetime.strptime(m.group(1), "%Y-%m-%d") + dt.timedelta(
        hours=int(m.group(2)), minutes=int(m.group(3)), seconds=int(m.group(4)))


def merge_sessions(durations_s, gap_s):
    """{recording: session name}. durations_s: {recording: seconds}. Recordings sorted by start; a recording joins
    the running session when it starts at most gap_s seconds after the latest end seen so far (overlaps join too)."""
    order = sorted(durations_s, key=recording_start)
    out, n, end = {}, 0, None
    for rec in order:
        start = recording_start(rec)
        if end is None or (start - end).total_seconds() > gap_s:
            n += 1
        out[rec] = f"SESSION{n:03d}"
        stop = start + dt.timedelta(seconds=durations_s[rec])
        end = stop if end is None or stop > end else end
    return out


def read_durations(map_path):
    """{recording: highest labelled frame index / 25 fps} from the sequence map."""
    last = collections.defaultdict(int)
    with open(map_path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            last[r["sequence"]] = max(last[r["sequence"]], int(r["index_in_sequence"]))
    return {s: k / FRAME_RATE for s, k in last.items()}


def build(data, map_path, gap_s=60.0, seed=2026):
    """Write the three files described above into `data`; returns the meta dictionary."""
    with open(os.path.join(data, "frame_ids.txt"), encoding="utf-8") as f:
        ids = [ln.strip() for ln in f if ln.strip()]
    recording = [i.rsplit("_", 1)[0] for i in ids]
    session_of = merge_sessions({r: d for r, d in read_durations(map_path).items() if r in set(recording)}, gap_s)
    counts = collections.Counter(session_of[r] for r in recording)
    assign = radial_split.assign_balanced(counts, seed)
    rows = radial_valeo.split_indices([session_of[r] for r in recording], assign)
    with open(os.path.join(data, "split_session.json"), "x", encoding="utf-8") as f:
        json.dump({"frames": rows}, f)
    with open(os.path.join(data, "frame_ids_session.txt"), "x", encoding="utf-8") as f:
        f.writelines(f"{session_of[r]}_{i.rsplit('_', 1)[1]}\n" for r, i in zip(recording, ids))
    meta = dict(gap_s=gap_s, seed=seed, sessions=len(counts), frames={k: len(v) for k, v in rows.items()},
                session_recordings={s: sorted(r for r in session_of if session_of[r] == s) for s in sorted(counts)},
                session_split=dict(sorted(assign.items())))
    with open(os.path.join(data, "meta_session.json"), "x", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True), p.add_argument("--map", required=True)
    p.add_argument("--gap_s", type=float, default=60.0), p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    m = build(a.data, a.map, a.gap_s, a.seed)
    print("sessions", m["sessions"], "frames", m["frames"])


if __name__ == "__main__":
    main()
