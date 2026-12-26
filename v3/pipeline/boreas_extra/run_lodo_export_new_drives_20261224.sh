#!/bin/bash
# Export the logits of the 24 extra Boreas drives with every leave-one-drive-out network (5 seeds each).
# Purpose : the registered Boreas protocol calibrates the network that left drive j out on 9 other original drives plus the 15 clear
#           extra drives (24 units) and evaluates on drive j; every net needs logits of the extra drives it has never seen.
# Input   : data_boreas_lodo/<j>/runs/seed2026..2030 (finished), prepared extra batches in $STATE/prepare_b<k>.
# Output  : $D/logits_boreas_lodo_new_20261224/<j>/b<k>/<drive>/seed<s>/test_*.npy; markers $STATE/lodo_new_<j>_b<k>.done;
#           log lodo_export_new_<ts>.log ending in LODO_EXPORT_DONE. Existing folders are never replaced.
# Rules   : waits until the LODO training logged LODO_SEEDS_DONE; GPU etiquette: runs a job only while at most GPU_MAX_MIB
#           (default 9000) are in use, otherwise waits (no CPU fallback: the export is long). Rerun is safe: markers skip finished jobs.
#           LODO_DRY=1 prints the commands without waiting or running.
set -euo pipefail
P="${P:-$(cd "$(dirname "$0")" && pwd)}"
D="${D:-DATA}"
STATE="${STATE:-$P/boreas_extra_state}"
OUT="${OUT:-$D/logits_boreas_lodo_new_20261224}"
PY="${PY:-python3}"
GPU_MAX_MIB="${GPU_MAX_MIB:-9000}"
mkdir -p "$STATE"
if [ -z "${LODO_DRY:-}" ]; then
  exec 9>"$P/.lodo_export_new.lock"; flock -n 9 || { echo "already running"; exit 1; }
  LOG="$P/lodo_export_new_$(date +%Y%m%d_%H%M%S).log"; set -C; : > "$LOG"; set +C
  exec >>"$LOG" 2>&1
fi
export PYTHONDONTWRITEBYTECODE=1
say() { echo "[$(date +%F' '%T)] $*"; }
if [ -z "${LODO_DRY:-}" ]; then
  until grep -qs LODO_SEEDS_DONE "$P"/train_boreas_lodo_seeds_*.log; do sleep 120; done
fi
mapfile -t DRIVES < <(ls -d "${LODO_ROOT:-$P/data_boreas_lodo}"/boreas-* | xargs -n1 basename)
mapfile -t PREPS < <(cat "$STATE"/prepare_b[0-9] "$STATE"/prepare_b[0-9][0-9] 2>/dev/null)
say "held-out drives: ${#DRIVES[@]}, extra batches: ${#PREPS[@]}"
for j in "${DRIVES[@]}"; do
  for ((k=1; k<=${#PREPS[@]}; k++)); do
    M="$STATE/lodo_new_${j}_b$k.done"
    [ ! -e "$M" ] || continue
    if [ -n "${LODO_DRY:-}" ]; then
      echo "DRY: export_new_data --train_data data_boreas_lodo/$j --new_data ${PREPS[k-1]} --out $OUT/$j/b$k"; continue
    fi
    while :; do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
      [ "$used" -le "$GPU_MAX_MIB" ] && break
      say "GPU busy (${used} MiB), waiting"; sleep 300
    done
    say "export $j batch $k"
    mkdir -p "$OUT/$j"
    ( cd "$P/code_shift" && nice "$PY" -u -m missctl.model.export_new_data --train_data "$P/data_boreas_lodo/$j" \
        --new_data "${PREPS[k-1]}" --out "$OUT/$j/b$k" )
    touch "$M"
  done
done
say "LODO_EXPORT_DONE"
