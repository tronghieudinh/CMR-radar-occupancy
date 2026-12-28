#!/bin/bash
# Runs addendum B39a (fixed grid against rank-based candidates under monotone score maps) and B40 (selection on a separate set with an
# extended grid, stability of a same-data selection), RADIal, from a clone at the addendum tag. New folders only; nothing is overwritten.
# Usage: FREEZE_TAG=<tag> run_addendum_b39_b40.sh OUT [pilot|b39a|b40sel|b40last|all]
#   pilot : one network per analysis (identity checks only; the files are not results)
# Environment (required): ROOT (RADIal run folders and registered results), DATA (last-epoch exports), LASTDIR (TN2 rows of the last-epoch run).
#   Optional: PY (python), JOBS (processes, default 4).
set -uo pipefail
: "${FREEZE_TAG:?set FREEZE_TAG}" "${ROOT:?set ROOT}" "${DATA:?set DATA}" "${LASTDIR:?set LASTDIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"; JOBS="${JOBS:-4}"
REG="$ROOT/registered_v3-freeze-20261225"; TN2=$(ls "$REG"/radial/tn2_rows_*.csv | tail -1); LAST_TN2=$(ls "$LASTDIR"/tn2_rows_*.csv | tail -1)
SEL=(); LAST=(); L="$DATA/lastepoch_export_20261225/last"
for f in radial_runs_balanced_fp32 radial_runs_balanced_unet_reversed; do for s in 2026 2027 2028 2029 2030; do SEL+=("$ROOT/$f/seed$s"); LAST+=("$L/$f/seed$s"); done; done
OUT=$1; MODE=${2:-all}
mkdir "$OUT" || { echo "output folder exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; cd "$HERE" || exit 1
step() {   # step NAME COMMAND...
  local name=$1; shift
  echo "[$(date +%T)] $name"; nice -n 10 "$@" > "$OUT/$name.log" 2>&1 || { echo "$name failed, see $OUT/$name.log"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
}
if [ "$MODE" = pilot ]; then
  step pilot_b39a "$PY" addendum_radial_grid_resolution.py --runs "${SEL[0]}" --registered_rows "$TN2" --out "$OUT/pilot_b39a" --freeze_tag "$FREEZE_TAG" --jobs 1
  step pilot_b40 "$PY" addendum_radial_selection_stability.py --runs "${SEL[0]}" --registered_rows "$TN2" --out "$OUT/pilot_b40" --freeze_tag "$FREEZE_TAG" --jobs 1
  echo "[$(date +%T)] PILOT_DONE"; exit 0
fi
[ "$MODE" = b39a ] || [ "$MODE" = all ] && step b39a "$PY" addendum_radial_grid_resolution.py --runs "${SEL[@]}" --registered_rows "$TN2" --out "$OUT/b39a" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
[ "$MODE" = b40sel ] || [ "$MODE" = all ] && step b40sel "$PY" addendum_radial_selection_stability.py --runs "${SEL[@]}" --registered_rows "$TN2" --out "$OUT/b40_selected" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
[ "$MODE" = b40last ] || [ "$MODE" = all ] && step b40last "$PY" addendum_radial_selection_stability.py --runs "${LAST[@]}" --registered_rows "$LAST_TN2" --out "$OUT/b40_last" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
echo "[$(date +%T)] ADDENDA_B39_B40_DONE"
