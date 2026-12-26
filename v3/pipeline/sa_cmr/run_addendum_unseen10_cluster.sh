#!/bin/bash
# Runs the addenda B14 (unseen-10 calibration pool) and B15 (cluster-weight ablation) on the Boreas leave-one-drive-out networks,
# from a clone at the addendum tag. New folders only; nothing is overwritten.
# Usage: FREEZE_TAG=<tag> REGISTERED_ROWS=<boreas_rows csv> run_addendum_unseen10_cluster.sh OUT [pilot|b14|b15|all]
#   pilot : one held-out drive, one seed, centre and one other variant of B15 (timing only; its files are not results)
# Environment: LODO (folder with the boreas-* leave-one-drive-out folders), NEW (folder with the extra-drive exports), PY (python),
#   JOBS (processes, default 18).
set -uo pipefail
: "${FREEZE_TAG:?set FREEZE_TAG}"; : "${REGISTERED_ROWS:?set REGISTERED_ROWS}"; : "${LODO:?set LODO}"; : "${NEW:?set NEW}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"; JOBS="${JOBS:-18}"
OUT=$1; MODE=${2:-all}
mkdir "$OUT" || { echo "output folder exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1; cd "$HERE" || exit 1
if [ "$MODE" = pilot ]; then
  H=""; for d in "$LODO"/boreas-*; do H=$(basename "$d"); break; done
  echo "[$(date +%T)] pilot on $H"
  "$PY" addendum_boreas_cluster_ablation.py --lodo_root "$LODO" --new_root "$NEW" --registered_rows "$REGISTERED_ROWS" --out "$OUT/pilot" --freeze_tag "$FREEZE_TAG" --jobs 1 --held_out "$H" --seeds 2026 --only kappa0 > "$OUT/pilot.log" 2>&1 || { echo "pilot failed"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
  echo "[$(date +%T)] PILOT_DONE"; exit 0
fi
if [ "$MODE" = b14 ] || [ "$MODE" = all ]; then
  echo "[$(date +%T)] B14"
  "$PY" addendum_boreas_unseen10.py --lodo_root "$LODO" --new_root "$NEW" --registered_rows "$REGISTERED_ROWS" --out "$OUT/unseen10" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS" > "$OUT/unseen10.log" 2>&1 || { echo "B14 failed"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
fi
if [ "$MODE" = b15 ] || [ "$MODE" = all ]; then
  echo "[$(date +%T)] B15"
  "$PY" addendum_boreas_cluster_ablation.py --lodo_root "$LODO" --new_root "$NEW" --registered_rows "$REGISTERED_ROWS" --out "$OUT/cluster" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS" > "$OUT/cluster.log" 2>&1 || { echo "B15 failed"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
fi
echo "[$(date +%T)] ADDENDA_B14_B15_DONE"
