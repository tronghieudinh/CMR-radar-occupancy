"""Tell the cron watcher whether the extra-Boreas chain has work to do now.

Purpose : avoid creating a chain log every 30 minutes while nothing can progress.
Input   : --state marker folder, --batches batches.txt (one batch of sequences per line), --logs download logs.
Output  : prints "work" if a fully downloaded batch still lacks its prepare/export marker, or if all batches
          are exported and the inventory is missing; otherwise prints "none".
"""
import argparse
import os

from boreas_extra_lib import completed_sequences


def decide(state, batches, log_text):
    done = completed_sequences(log_text)
    allx = True
    for k, line in enumerate(batches, 1):
        seqs = line.split()
        ready = all(s in done for s in seqs)
        have = os.path.exists(f"{state}/prepare_b{k}") and os.path.exists(f"{state}/export_b{k}")
        allx &= os.path.exists(f"{state}/export_b{k}")
        if ready and not have:
            return "work"
    if allx and not os.path.exists(f"{state}/inventory.ok"):
        return "work"
    return "none"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--batches", required=True)
    ap.add_argument("--logs", nargs="*", default=[])
    a = ap.parse_args()
    text = "\\n".join(open(p, encoding="utf-8", errors="replace").read() for p in a.logs)
    print(decide(a.state, [l for l in open(a.batches).read().splitlines() if l.strip()], text))
