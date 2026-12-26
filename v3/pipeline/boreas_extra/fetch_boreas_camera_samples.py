"""Download a few camera frames per Boreas sequence to judge the weather by eye.

Purpose : the public weather table covers only part of the sequences; camera samples give the
          evidence for the fixed role rule (precipitation, snow cover, night).
Input   : sequence names, number of frames per sequence, output folder.
Output  : <out>/<sequence>_<k>.png (public bucket s3://boreas, CC BY 4.0, about 1 MB each).
Run     : python fetch_boreas_camera_samples.py --out DIR --k 3 SEQ [SEQ ...]
"""
import argparse
import os
import re
import urllib.request
import xml.etree.ElementTree as ET

from boreas_extra_lib import evenly_spaced

BASE = "https://boreas.s3.amazonaws.com/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_keys(prefix):
    keys, tok = [], None
    while True:
        u = f"{BASE}?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.request.quote(tok)}" if tok else "")
        r = ET.fromstring(urllib.request.urlopen(u, timeout=60).read())
        keys += [c.find("s:Key", NS).text for c in r.findall("s:Contents", NS)]
        t = r.find("s:NextContinuationToken", NS)
        if t is None:
            return keys
        tok = t.text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("sequences", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for s in a.sequences:
        keys = sorted(k for k in list_keys(f"{s}/camera/") if re.search(r"\.png$", k))
        for j, k in enumerate(evenly_spaced(keys, a.k)):
            dest = f"{a.out}/{s}_{j}.png"
            if not os.path.exists(dest):
                urllib.request.urlretrieve(BASE + k, dest)
        print(s, len(keys), "camera frames listed")


if __name__ == "__main__":
    main()
