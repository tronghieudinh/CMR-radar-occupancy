#!/bin/bash
# Runs the two addenda B11 (forward lattice planner) and B12 (per-recording losses with bootstrap intervals) on the ten registered
# RADIal networks, from a clone at the addendum tag. New folders only; nothing is overwritten.
# Usage: FREEZE_TAG=<tag> run_addendum_lattice_bootstrap.sh OUT        (OUT must not exist)
# Environment: ROOT (folder with the radial runs; default PROJECT), PY (python with PyTorch),
#   TN3 (the registered tn3_summary csv for the identity check), JOBS (processes of the lattice step, default 18).
set -uo pipefail
: "${FREEZE_TAG:?set FREEZE_TAG}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-PROJECT}"; PY="${PY:-python3}"; JOBS="${JOBS:-18}"
TN3="${TN3:?set TN3 to the registered tn3_summary csv}"
OUT=$1; mkdir "$OUT" || { echo "output folder exists"; exit 1; }
RUNS=(); for f in radial_runs_balanced_fp32 radial_runs_balanced_unet_reversed; do for s in 2026 2027 2028 2029 2030; do RUNS+=("$ROOT/$f/seed$s"); done; done
export PYTHONDONTWRITEBYTECODE=1; cd "$HERE" || exit 1
echo "[$(date +%T)] bootstrap"
"$PY" addendum_unit_bootstrap.py --runs "${RUNS[@]}" --out "$OUT/bootstrap" --freeze_tag "$FREEZE_TAG" --jobs 5 --tn3_summary "$TN3" > "$OUT/bootstrap.log" 2>&1 || { echo "bootstrap failed"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
echo "[$(date +%T)] lattice"
"$PY" registered_radial_tn3_tn5.py --runs "${RUNS[@]}" --out "$OUT/lattice" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS" --planners lattice > "$OUT/lattice.log" 2>&1 || { echo "lattice failed"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
echo "[$(date +%T)] ADDENDA_B11_B12_DONE"
