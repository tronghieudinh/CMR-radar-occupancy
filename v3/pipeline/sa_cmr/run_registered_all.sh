#!/bin/bash
# Run every registered measurement of design v3 once, in dependency order, from a frozen repository.
# Purpose : the one-time evaluation on the locked test split (RADIal) and on the held-out drives (Boreas).
# Guards  : HEAD must be the commit of the freeze tag ($FREEZE_TAG), the working tree clean, and the hashes of
#           v3/plan/FREEZE_MANIFEST.sha256 must match; every driver checks the tag again. The output folder must not exist:
#           a registered evaluation is made once, and a failed step is resumed (its marker is missing), never repeated for a better number.
# Steps   : tn1 (invariance, val only) -> radial (TN2, G1, G2, OS-CFAR, temperature, LTS on test) -> radial_tn3_tn5 ->
#           radial_full (0-103 m) -> radial_splits (split3001-3004) -> boreas_tn3 -> boreas_tn4 -> boreas_tn5. The Boreas offline steps need the 40 LODO exports (markers lodo_new_*_b*.done).
# Output  : $OUT/<step>/ (CSV files, time-stamped), $OUT/logs/<step>.log, markers $OUT/.done_<step>, $OUT/REGISTERED_RUN.txt
#           (tag, commit, start and end time). Copy $OUT/* to v3/results/registered/ afterwards.
# Env     : FREEZE_TAG (required); ROOT, DATA, OUT, PY, JOBS override the machine defaults (this is for the i9). REG_DRY=1 prints the
#           commands after the guards and runs nothing.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
: "${FREEZE_TAG:?set FREEZE_TAG to the freeze tag}"
ROOT="${ROOT:-PROJECT}"
DATA="${DATA:-DATA}"
PY="${PY:-python3}"
JOBS="${JOBS:-18}"
OUT="${OUT:-$ROOT/registered_$FREEZE_TAG}"
LABELS="${LABELS:-$DATA/radial_extracted/RADIal/labels.csv}"
LODO_ROOT="${LODO_ROOT:-$ROOT/data_boreas_lodo}"
NEW_ROOT="${NEW_ROOT:-$DATA/logits_boreas_lodo_new_20261224}"
STATE="${STATE:-$ROOT/boreas_extra_state}"
SC="$REPO/v3/pipeline/sa_cmr"
dry() { [ -n "${REG_DRY:-}" ]; }

# guards
[ "$(git -C "$REPO" rev-parse "refs/tags/$FREEZE_TAG^{commit}" 2>/dev/null || echo none)" = "$(git -C "$REPO" rev-parse HEAD)" ] \
  || { echo "HEAD is not the commit of tag $FREEZE_TAG"; exit 2; }
git -C "$REPO" diff --quiet HEAD -- || { echo "working tree is not clean"; exit 2; }
( cd "$REPO" && sha256sum -c --quiet v3/plan/FREEZE_MANIFEST.sha256 ) || { echo "freeze manifest does not match the files"; exit 2; }
[ ! -e "$OUT" ] || [ -e "$OUT/REGISTERED_RUN.txt" ] || { echo "$OUT exists"; exit 2; }
[ ! -e "$OUT/.done_all" ] || { echo "registered run already finished in $OUT"; exit 2; }
if ! dry; then
  n=$(ls "$STATE"/lodo_new_*_b*.done 2>/dev/null | wc -l)
  [ "$n" -ge 40 ] || { echo "only $n of 40 LODO exports are done"; exit 2; }
  mkdir -p "$OUT/logs"
  [ -e "$OUT/REGISTERED_RUN.txt" ] || printf 'tag %s\ncommit %s\nstart %s\n' "$FREEZE_TAG" "$(git -C "$REPO" rev-parse HEAD)" "$(date '+%F %T')" > "$OUT/REGISTERED_RUN.txt"
fi

RUNS=()
for f in radial_runs_balanced_fp32 radial_runs_balanced_unet_reversed; do for s in 2026 2027 2028 2029 2030; do RUNS+=("$ROOT/$f/seed$s"); done; done
SPLIT_RUNS=(); for k in 1 2 3 4; do SPLIT_RUNS+=("$ROOT/radial_runs_split300${k}_fp32/seed2026"); done
EXPORTS=("$DATA/logits_boreas_shift_20261206_112817" "$DATA/logits_boreas_rain_20261206_112817")
for k in 1 2 3 4; do EXPORTS+=("$(cat "$STATE/export_b$k" 2>/dev/null || echo "$DATA/MISSING_export_b$k")"); done

step() {   # step NAME COMMAND...
  local name="$1"; shift
  if dry; then echo "DRY[$name]: $*"; return; fi
  [ ! -e "$OUT/.done_$name" ] || { echo "skip $name (done)"; return; }
  mkdir -p "$OUT/$name"
  echo "[$(date +%T)] $name"; "$@" > "$OUT/logs/$name.log" 2>&1 || { echo "step $name failed, see $OUT/logs/$name.log"; exit 1; }
  touch "$OUT/.done_$name"
}

export PYTHONDONTWRITEBYTECODE=1
cd "$SC"
step tn1 "$PY" tn1_tn2_radial_val.py --runs "${RUNS[@]}" --labels_csv "$LABELS" --out "$OUT/tn1" --splits 2 --jobs "$JOBS" --tn1
step radial "$PY" registered_radial.py --runs "${RUNS[@]}" --labels_csv "$LABELS" --out "$OUT/radial" --freeze_tag "$FREEZE_TAG" --jobs 5
step radial_tn3_tn5 "$PY" registered_radial_tn3_tn5.py --runs "${RUNS[@]}" --out "$OUT/radial_tn3_tn5" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
step radial_full "$PY" registered_radial_range_splits.py --mode full --runs "${RUNS[@]}" --labels_csv "$LABELS" --out "$OUT/radial_full" --freeze_tag "$FREEZE_TAG" --jobs 5
step radial_splits "$PY" registered_radial_range_splits.py --mode splits --runs "${SPLIT_RUNS[@]}" --labels_csv "$LABELS" --out "$OUT/radial_splits" --freeze_tag "$FREEZE_TAG" --jobs 4
step boreas_tn3 "$PY" registered_boreas.py --lodo_root "$LODO_ROOT" --new_root "$NEW_ROOT" --out "$OUT/boreas_tn3" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
step boreas_tn4 "$PY" registered_boreas_tn4.py --export_roots "${EXPORTS[@]}" --out "$OUT/boreas_tn4" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
step boreas_tn5 "$PY" registered_boreas_tn5.py --lodo_root "$LODO_ROOT" --new_root "$NEW_ROOT" --out "$OUT/boreas_tn5" --freeze_tag "$FREEZE_TAG" --jobs "$JOBS"
if ! dry; then touch "$OUT/.done_all"; printf 'end %s\n' "$(date '+%F %T')" >> "$OUT/REGISTERED_RUN.txt"; echo "ALL DONE: $OUT"; fi
