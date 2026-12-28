#!/bin/bash
# Runs addendum B33 (calibration across days, gap sweep, temperature baseline fitted on separate recordings) on the ten registered RADIal
# networks, from a clone at the addendum tag. New folders only; nothing is overwritten.
# Usage: FREEZE_TAG=<tag> run_addendum_b33.sh OUT [pilot|day|gap|tempsplit|all]
#   pilot : one network per analysis (identity checks only; the files are not results)
# Environment (required): ROOT (folder with the registered results and the RADIal run folders).
#   Optional: REGDIR (folder of the registered results, default $ROOT/registered_v3-freeze-20261225), PY (python), JOBS (processes, default 5).
set -uo pipefail
: "${FREEZE_TAG:?set FREEZE_TAG}" "${ROOT:?set ROOT}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"; JOBS="${JOBS:-5}"
REG="${REGDIR:-$ROOT/registered_v3-freeze-20261225}"
OUT=$1; MODE=${2:-all}
mkdir "$OUT" || { echo "output folder exists"; exit 1; }
RUNS=(); for f in radial_runs_balanced_fp32 radial_runs_balanced_unet_reversed; do for s in 2026 2027 2028 2029 2030; do RUNS+=("$ROOT/$f/seed$s"); done; done
TN2=$(ls "$REG"/radial/tn2_rows_*.csv | tail -1); LTS=$(ls "$REG"/radial/lts_rows_*.csv | tail -1)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; cd "$HERE" || exit 1
step() {   # step NAME COMMAND...
  local name=$1; shift
  echo "[$(date +%T)] $name"; nice -n 10 "$@" > "$OUT/$name.log" 2>&1 || { echo "$name failed, see $OUT/$name.log"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
}
run() {   # run NAME ANALYSIS RUNS...
  local name=$1 an=$2; shift 2
  step "$name" "$PY" addendum_radial_robustness.py --analysis "$an" --runs "$@" --registered_rows "$TN2" --registered_lts_rows "$LTS" --out "$OUT/$name" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
}
if [ "$MODE" = pilot ]; then
  for an in day gap tempsplit; do run "pilot_$an" "$an" "${RUNS[0]}"; done
  echo "[$(date +%T)] PILOT_DONE"; exit 0
fi
for an in day gap tempsplit; do
  if [ "$MODE" = "$an" ] || [ "$MODE" = all ]; then run "$an" "$an" "${RUNS[@]}"; fi
done
echo "[$(date +%T)] ADDENDUM_B33_DONE"
