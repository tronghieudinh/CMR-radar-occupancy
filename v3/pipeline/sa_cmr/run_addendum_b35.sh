#!/bin/bash
# Runs addendum B35 (vehicle detection by range and coverage, LTS fitted on separate recordings, step-size trade-off on the weather streams,
# edge cells of a few frames) from a clone at the addendum tag. New folders only; nothing is overwritten.
# Usage: FREEZE_TAG=<tag> run_addendum_b35.sh OUT [pilot|vehicle|ltssplit|eta|edge|all]
#   pilot : one network (or seed) per analysis; identity checks only, the files are not results
# Environment (required): ROOT (RADIal run folders, registered results, Boreas export state), DATA (logit exports, RADIal labels.csv under
#   radial_extracted/RADIal), LODO (folder with the Boreas leave-one-drive-out runs).
#   Optional: REGDIR (default $ROOT/registered_v3-freeze-20261225), PY (python), JOBS (default 5).
set -uo pipefail
: "${FREEZE_TAG:?set FREEZE_TAG}" "${ROOT:?set ROOT}" "${DATA:?set DATA}" "${LODO:?set LODO}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"; JOBS="${JOBS:-5}"
REG="${REGDIR:-$ROOT/registered_v3-freeze-20261225}"; STATE="$ROOT/boreas_extra_state"
OUT=$1; MODE=${2:-all}
mkdir "$OUT" || { echo "output folder exists"; exit 1; }
RUNS=(); for f in radial_runs_balanced_fp32 radial_runs_balanced_unet_reversed; do for s in 2026 2027 2028 2029 2030; do RUNS+=("$ROOT/$f/seed$s"); done; done
TN2=$(ls "$REG"/radial/tn2_rows_*.csv | tail -1); LTS=$(ls "$REG"/radial/lts_rows_*.csv | tail -1); G3=$(ls "$REG"/boreas_tn4/g3_rows_*.csv | tail -1)
LABELS="$DATA/radial_extracted/RADIal/labels.csv"
EXPORTS=("$DATA/logits_boreas_shift_20261206_112817" "$DATA/logits_boreas_rain_20261206_112817")
for k in 1 2 3 4; do EXPORTS+=("$(cat "$STATE/export_b$k")"); done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; cd "$HERE" || exit 1
step() {   # step NAME COMMAND...
  local name=$1; shift
  echo "[$(date +%T)] $name"; nice -n 10 "$@" > "$OUT/$name.log" 2>&1 || { echo "$name failed, see $OUT/$name.log"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
}
vehicle() { step "$1" "$PY" addendum_radial_vehicle_detection.py --runs "${@:2}" --labels_csv "$LABELS" --registered_rows "$TN2" --out "$OUT/$1" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"; }
ltssplit() { step "$1" "$PY" addendum_radial_robustness.py --analysis ltssplit --runs "${@:2}" --registered_rows "$TN2" --registered_lts_rows "$LTS" --out "$OUT/$1" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"; }
eta() { step "$1" "$PY" addendum_online_eta_tradeoff.py --export_roots "${EXPORTS[@]}" --registered_g3_rows "$G3" --out "$OUT/$1" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS" "${@:2}"; }
edge() {
  H=$(basename "$(ls -d "$LODO"/boreas-* | head -1)")
  step "$1" "$PY" ../audit/export_edge_cells.py --radial_run "${RUNS[0]}" --labels_csv "$LABELS" --boreas_run "$LODO/$H/runs/seed2026" --out "$OUT/b35_edge_cells"
}
if [ "$MODE" = pilot ]; then
  vehicle pilot_vehicle "${RUNS[0]}"; ltssplit pilot_ltssplit "${RUNS[0]}"; eta pilot_eta --seeds 2026; edge pilot_edge
  echo "[$(date +%T)] PILOT_DONE"; exit 0
fi
[ "$MODE" = vehicle ] || [ "$MODE" = all ] && vehicle vehicle "${RUNS[@]}"
[ "$MODE" = eta ] || [ "$MODE" = all ] && eta eta
[ "$MODE" = edge ] || [ "$MODE" = all ] && edge edge
[ "$MODE" = ltssplit ] || [ "$MODE" = all ] && ltssplit ltssplit "${RUNS[@]}"
echo "[$(date +%T)] ADDENDUM_B35_DONE"
