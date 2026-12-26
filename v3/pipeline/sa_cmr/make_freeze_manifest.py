"""Write the freeze manifest: SHA-256 of every file that defines the registered measurement.

Purpose : before the test split is opened, the design, the configuration, the calibration core and every pipeline driver are hashed.
          `run_registered_all.sh` checks the manifest (sha256sum -c) before any registered run, and the git tag fixes the commit.
Files   : the four registered files of registered_radial.REGISTERED_FILES, every *.py of v3/pipeline/sa_cmr (not tests), and the
          configuration of the figures and tables (paper/gen_*.py, make_numbers.py, make_figures.py).
Output  : v3/plan/FREEZE_MANIFEST.sha256, lines "<hash>  <path>" relative to the repository root (sha256sum format), sorted.
Run     : python make_freeze_manifest.py [--repo ROOT] [--out FILE]
"""
import argparse
import glob
import hashlib
import os

FIXED = ["v3/plan/DESIGN_TN1_TN6.md", "v3/plan/config_prereg.yaml", "v3/plan/sa_cmr_core.py", "v3/pipeline/sa_cmr/sa_cmr_pipeline.py"]
PATTERNS = ["v3/pipeline/sa_cmr/*.py", "v3/pipeline/sa_cmr/*.sh", "v3/paper/gen_*.py", "v3/paper/make_numbers.py", "v3/paper/make_figures.py"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files(repo):
    out = set(FIXED)
    for pat in PATTERNS:
        out |= {os.path.relpath(p, repo) for p in glob.glob(os.path.join(repo, pat))}
    return sorted(out)


def manifest_lines(repo):
    return [f"{sha256(os.path.join(repo, f))}  {f}" for f in files(repo)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.repo, "v3", "plan", "FREEZE_MANIFEST.sha256")
    lines = manifest_lines(a.repo)
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{len(lines)} files hashed -> {out}")


if __name__ == "__main__":
    main()
