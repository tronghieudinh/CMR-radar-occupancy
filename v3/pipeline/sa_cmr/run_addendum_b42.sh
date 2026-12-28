#!/bin/bash
# Addendum B42, evaluation part: cuts the exports of the networks trained on the three-way split into calibration, selection, and test
# parts, repeats the registered evaluation on them, and selects the loss parameters on the selection recordings. New folders only.
# Usage: FREEZE_TAG=<tag> run_addendum_b42.sh OUT [views|registered|threeway|all]
# Environment (required): PROJECT (folder with radial_runs_sel_fp32, radial_runs_sel_unet, data_radial_valeo_sel), LABELS (RADIal labels.csv),
#   VIEWS (new folder for the cut exports). Optional: PY (python), JOBS (processes, default 4).
set -uo pipefail
: "${FREEZE_TAG:?set FREEZE_TAG}" "${PROJECT:?set PROJECT}" "${LABELS:?set LABELS}" "${VIEWS:?set VIEWS}"
HERE="$(cd "$(dirname "$0")" && pwd)"; AUDIT="$HERE/../audit"
PY="${PY:-python3}"; JOBS="${JOBS:-4}"
OUT=$1; MODE=${2:-all}
MAN="$PROJECT/data_radial_valeo_sel/selection_manifest.json"
mkdir "$OUT" || { echo "output folder exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; cd "$HERE" || exit 1
step() {   # step NAME COMMAND...
  local name=$1; shift
  echo "[$(date +%T)] $name"; nice -n 10 "$@" > "$OUT/$name.log" 2>&1 || { echo "$name failed, see $OUT/$name.log"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
}
RUNS=(); for f in sel_fp32 sel_unet; do for s in 2026 2027 2028 2029 2030; do RUNS+=("$VIEWS/radial_runs_$f/seed$s"); done; done
if [ "$MODE" = views ] || [ "$MODE" = all ]; then
  mkdir -p "$VIEWS" || exit 1
  for f in sel_fp32 sel_unet; do for s in 2026 2027 2028 2029 2030; do
    step "view_${f}_$s" "$PY" "$AUDIT/split_selection_exports.py" --run "$PROJECT/radial_runs_$f/seed$s" --manifest "$MAN" --out "$VIEWS/radial_runs_$f/seed$s"
  done; done
fi
[ "$MODE" = registered ] || [ "$MODE" = all ] && step registered "$PY" registered_radial.py --runs "${RUNS[@]}" --labels_csv "$LABELS" --out "$OUT/registered" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
[ "$MODE" = threeway ] || [ "$MODE" = all ] && step threeway "$PY" addendum_radial_selection_threeway.py --runs "${RUNS[@]}" --out "$OUT/threeway" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
echo "[$(date +%T)] ADDENDUM_B42_DONE"
