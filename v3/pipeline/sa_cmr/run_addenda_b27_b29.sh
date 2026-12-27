#!/bin/bash
# Runs the addenda B27 (loss parameters chosen on a separate selection set, RADIal), B28 (edge term on Boreas) and B29 (short-horizon
# behavior of the online rule and gate coverage) from a clone at the addendum tag. New folders only; nothing is overwritten.
# Usage: FREEZE_TAG=<tag> run_addenda_b27_b29.sh OUT [pilot|b28|b29|b27|all]
#   pilot : one network or one held-out drive per addendum (identity checks only; the files are not results)
# Environment (required): ROOT (folder with the Boreas leave-one-drive-out data, the registered results and the export state), DATA (folder with the
#   logit exports and the last-epoch RADIal exports), LASTDIR (folder with the TN2 rows of the last-epoch run, addendum B9).
#   Optional: PY (python), JOBS28, JOBS29, JOBS27 (processes).
set -uo pipefail
: "${FREEZE_TAG:?set FREEZE_TAG}"
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${ROOT:?set ROOT}" "${DATA:?set DATA}" "${LASTDIR:?set LASTDIR}"
PY="${PY:-python3}"; JOBS28="${JOBS28:-12}"; JOBS29="${JOBS29:-5}"; JOBS27="${JOBS27:-5}"
REG="$ROOT/registered_v3-freeze-20261225"; STATE="$ROOT/boreas_extra_state"
LODO="$ROOT/data_boreas_lodo"; NEW="$DATA/logits_boreas_lodo_new_20261224"
BOREAS_ROWS=$(ls "$REG"/boreas_tn3/boreas_rows_*.csv | tail -1); G3_ROWS=$(ls "$REG"/boreas_tn4/g3_rows_*.csv | tail -1)
LAST_TN2=$(ls "$LASTDIR"/tn2_rows_*.csv | tail -1)
EXPORTS=("$DATA/logits_boreas_shift_20261206_112817" "$DATA/logits_boreas_rain_20261206_112817")
for k in 1 2 3 4; do EXPORTS+=("$(cat "$STATE/export_b$k")"); done
L="$DATA/lastepoch_export_20261225/last"
RUNS=(); for f in radial_runs_balanced_fp32 radial_runs_balanced_unet_reversed; do for s in 2026 2027 2028 2029 2030; do RUNS+=("$L/$f/seed$s"); done; done
OUT=$1; MODE=${2:-all}
mkdir "$OUT" || { echo "output folder exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; cd "$HERE" || exit 1
step() {   # step NAME COMMAND...
  local name=$1; shift
  echo "[$(date +%T)] $name"; nice -n 10 "$@" > "$OUT/$name.log" 2>&1 || { echo "$name failed, see $OUT/$name.log"; exit 1; }   # overwrite-ok: OUT is a new folder made by this script
}
if [ "$MODE" = pilot ]; then
  H=$(basename "$(ls -d "$LODO"/boreas-* | head -1)")
  step pilot_b28 "$PY" addendum_boreas_edge_ablation.py --lodo_root "$LODO" --new_root "$NEW" --registered_rows "$BOREAS_ROWS" --out "$OUT/pilot_b28" --freeze_tag "$FREEZE_TAG" --jobs 1 --held_out "$H" --seeds 2026
  step pilot_b29 "$PY" addendum_online_short_horizon.py --export_roots "${EXPORTS[@]}" --registered_g3_rows "$G3_ROWS" --out "$OUT/pilot_b29" --freeze_tag "$FREEZE_TAG" --jobs 1 --seeds 2026
  step pilot_b27 "$PY" addendum_radial_selection_split.py --runs "${RUNS[0]}" --registered_rows "$LAST_TN2" --out "$OUT/pilot_b27" --freeze_tag "$FREEZE_TAG" --jobs 1
  echo "[$(date +%T)] PILOT_DONE"; exit 0
fi
if [ "$MODE" = b28 ] || [ "$MODE" = all ]; then
  step b28 "$PY" addendum_boreas_edge_ablation.py --lodo_root "$LODO" --new_root "$NEW" --registered_rows "$BOREAS_ROWS" --out "$OUT/b28_edge" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS28"
fi
if [ "$MODE" = b29 ] || [ "$MODE" = all ]; then
  step b29 "$PY" addendum_online_short_horizon.py --export_roots "${EXPORTS[@]}" --registered_g3_rows "$G3_ROWS" --out "$OUT/b29_short_horizon" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS29"
fi
if [ "$MODE" = b27 ] || [ "$MODE" = all ]; then
  step b27 "$PY" addendum_radial_selection_split.py --runs "${RUNS[@]}" --registered_rows "$LAST_TN2" --out "$OUT/b27_selection" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS27"
fi
echo "[$(date +%T)] ADDENDA_B27_B29_DONE"
