"""Small helpers for the Boreas extra-drive pipeline (verification, inventory, camera samples).

Purpose : pure functions with known-answer tests (tests/test_boreas_extra.py), used by the
          command-line scripts next to this file and copied to the i9 machine.
Input   : none (library).
Output  : functions parse_download_log, count_files, frame_time_utc, solar_elevation_deg,
          evenly_spaced.
"""
import math
import os
import re
from datetime import datetime, timezone
from typing import Dict, List, Tuple

LOG_LINE = re.compile(r"^(boreas-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}): (\d+) radar \+ (\d+) lidar scans \+ (\d+) calib/pose files")


def parse_download_log(text: str) -> Dict[str, Tuple[int, int, int]]:
    """Map sequence -> (radar scans, lidar scans, calib/pose files) from the download log."""
    out = {}
    for line in text.splitlines():
        m = LOG_LINE.match(line.strip())
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    return out


def completed_sequences(text: str) -> set:
    """Sequences whose download finished: a header line followed by a 'done (' line before the next header."""
    done, cur = set(), None
    for line in text.splitlines():
        m = LOG_LINE.match(line.strip())
        if m:
            cur = m.group(1)
        elif cur and line.strip().startswith("done ("):
            done.add(cur)
            cur = None
    return done


def count_files(path: str) -> int:
    """Number of regular files below `path` (0 if it does not exist)."""
    return sum(len(f) for _, _, f in os.walk(path)) if os.path.isdir(path) else 0


def frame_time_utc(frame_id: str) -> datetime:
    """UTC time of a frame id such as 'boreas-2021-04-08-12-44-000_1617900271271733' (microseconds)."""
    return datetime.fromtimestamp(int(frame_id.rsplit("_", 1)[1]) / 1e6, tz=timezone.utc)


def solar_elevation_deg(t_utc: datetime, lat: float = 43.78, lon: float = -79.47) -> float:
    """Solar elevation (degrees, no refraction) from the NOAA low-precision formulas."""
    day = t_utc.timetuple().tm_yday
    hours = t_utc.hour + t_utc.minute / 60 + t_utc.second / 3600
    g = 2 * math.pi / 365 * (day - 1 + (hours - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = (hours * 60 + eqt + 4 * lon) % 1440
    ha = math.radians(tst / 4 - 180)
    la = math.radians(lat)
    s = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def evenly_spaced(items: List[str], k: int) -> List[str]:
    """k items spread evenly over a sorted list (first and last included when k >= 2)."""
    if k <= 0 or not items:
        return []
    if k >= len(items):
        return list(items)
    if k == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (k - 1))] for i in range(k)]
