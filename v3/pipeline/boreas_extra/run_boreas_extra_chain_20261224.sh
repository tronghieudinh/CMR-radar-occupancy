#!/bin/bash
# Chain for the extra Boreas sequences, batch by batch: verify -> convert (parallel) -> export logits -> inventory.
# Purpose : turn each batch of six downloaded sequences into converted folders and logits of the five saved
#           networks as soon as the batch is complete, without waiting for the whole download and without
#           touching any existing result (every output is a new, time-stamped folder).
# Input   : download logs download_boreas_extra_*.log (a batch is ready when all its sequences logged "done"),
#           batches.txt (one batch per line), networks in data_boreas/runs (those of the other weather drives).
# Output  : $D/data_boreas_extra_b<k>_<ts>, $D/logits_boreas_extra_b<k>_<ts>, $STATE/verify_b<k>_*.csv,
#           $STATE/inventory_*.csv, markers in $STATE (verify_b<k>.ok, prepare_b<k>, export_b<k>, ALL_DONE).
# Rerun   : safe at any time; finished steps are skipped by their markers. A failed step stops the chain and
#           writes $STATE/FAILED (remove it after fixing the cause). CHAIN_DRY=1 only prints commands.
# Parallel: ready batches are converted at the same time (one process each, up to PREP_JOBS); exports run one
#           after another on the GPU, or on the CPU while another job holds more than GPU_MAX_MIB (default 9000 MiB).
set -euo pipefail
P="${P:-$(cd "$(dirname "$0")" && pwd)}"
D="${D:-DATA}"
DEST="${DEST:-$D/boreas_project/boreas_extra}"
STATE="${STATE:-$P/boreas_extra_state}"
PIPE="${PIPE:-$P/boreas_extra_pipeline}"
PY="${PY:-python3}"
PREP_JOBS="${PREP_JOBS:-4}"
GPU_MAX_MIB="${GPU_MAX_MIB:-9000}"
mkdir -p "$STATE"
shopt -s nullglob
dl_logs=("$P"/download_boreas_extra_*.log)
[ ! -e "$STATE/ALL_DONE" ] && [ ! -e "$STATE/FAILED" ] || exit 0
[ "$(cd "$PIPE" && "$PY" chain_ready.py --state "$STATE" --batches "$PIPE/batches.txt" --logs "${dl_logs[@]}")" = work ] || exit 0
exec 9>"$P/.boreas_extra_chain.lock"; flock -n 9 || { echo "already running"; exit 1; }
LOG="$P/boreas_extra_chain_$(date +%Y%m%d_%H%M%S).log"; set -C; : > "$LOG"; set +C
exec >>"$LOG" 2>&1
export PYTHONDONTWRITEBYTECODE=1
say() { echo "[$(date +%F' '%T)] $*"; }
run() { if [ -n "${CHAIN_DRY:-}" ]; then echo "DRY: $*"; else "$@"; fi; }
fail() { say "FAILED: $*"; echo "$*" > "$STATE/FAILED"; exit 1; }
trap 'rc=$?; [ $rc -eq 0 ] || { [ -e "$STATE/FAILED" ] || echo "command failed (exit $rc), see $LOG" > "$STATE/FAILED"; }' EXIT
mapfile -t BATCHES < <(grep -v '^[[:space:]]*$' "$PIPE/batches.txt")
nb=${#BATCHES[@]}
say "batches: $nb"

# 1. verify every ready batch, 2. convert the ready batches in parallel
pids=(); ks=()
for ((k=1; k<=nb; k++)); do
  B="${BATCHES[k-1]}"
  ready=$("$PY" - "$PIPE" "$B" "${dl_logs[@]}" <<'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
from boreas_extra_lib import completed_sequences
seqs = sys.argv[2].split()
text = "\n".join(open(p, errors="replace").read() for p in sys.argv[3:])
print(int(all(s in completed_sequences(text) for s in seqs)))
PYEOF
)
  [ "$ready" = 1 ] || continue
  if [ ! -e "$STATE/verify_b$k.ok" ]; then
    printf '%s\n' $B > "$STATE/expected_b$k.txt"
    V="$STATE/verify_b${k}_$(date +%Y%m%d_%H%M%S).csv"
    say "verify batch $k"
    run "$PY" "$PIPE/verify_boreas_extra_download.py" --root "$DEST" --log "${dl_logs[@]}" --expected "$STATE/expected_b$k.txt" --out "$V" \
      || fail "batch $k downloaded incompletely, see $V (rerun run_download_boreas_extra_20261224.sh to resume)"
    touch "$STATE/verify_b$k.ok"
  fi
  if [ ! -e "$STATE/prepare_b$k" ] && [ "${#pids[@]}" -lt "$PREP_JOBS" ]; then
    OUT="$D/data_boreas_extra_b${k}_$(date +%Y%m%d_%H%M%S)"
    say "prepare batch $k -> $OUT (parallel)"
    ( cd "$P/code" && run nice -n 5 "$PY" -u main.py prepare-boreas --root "$DEST" --sequences $B --out "$OUT" \
        --chunk 40 --split_mode stratified --split 0,0,1 --seed 2026 > "$STATE/prepare_b$k.log" 2>&1 \
      && echo "$OUT" > "$STATE/prepare_b$k" ) &
    pids+=($!); ks+=($k)
  fi
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || fail "prepare of batch ${ks[$i]} failed, see $STATE/prepare_b${ks[$i]}.log"
done
[ ${#pids[@]} -eq 0 ] || say "prepare finished for batches: ${ks[*]}"

# 3. export logits, one batch at a time. Idle-GPU etiquette: when another job holds the GPU (more than GPU_MAX_MIB used),
#    the export runs on the CPU (--cpu, CPU_THREADS threads) instead of waiting or sharing the GPU. FAKE_GPU_USED_MIB is a test hook.
for ((k=1; k<=nb; k++)); do
  [ -e "$STATE/prepare_b$k" ] && [ ! -e "$STATE/export_b$k" ] || continue
  used="${FAKE_GPU_USED_MIB:-}"
  if [ -z "$used" ] && [ -z "${CHAIN_DRY:-}" ]; then used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); fi
  dev=()
  if [ -n "$used" ] && [ "$used" -gt "$GPU_MAX_MIB" ]; then dev=(--cpu --threads "${CPU_THREADS:-12}"); say "GPU busy (${used} MiB): export of batch $k on the CPU"; fi
  LOUT="$D/logits_boreas_extra_b${k}_$(date +%Y%m%d_%H%M%S)"
  say "export batch $k -> $LOUT ${dev[*]:-(GPU)}"
  ( cd "$P/code_shift" && run nice "$PY" -u -m missctl.model.export_new_data --train_data "$P/data_boreas" \
      --new_data "$(cat "$STATE/prepare_b$k")" --out "$LOUT" "${dev[@]}" )
  echo "$LOUT" > "$STATE/export_b$k"
done

# 4. inventory once every batch is exported
all=1; for ((k=1; k<=nb; k++)); do [ -e "$STATE/export_b$k" ] || all=0; done
if [ "$all" = 1 ] && [ ! -e "$STATE/inventory.ok" ]; then
  say "inventory"
  run "$PY" "$PIPE/inventory_boreas_extra.py" --data $(cat "$STATE"/prepare_b[0-9] "$STATE"/prepare_b[0-9][0-9] 2>/dev/null) --out "$STATE/inventory_$(date +%Y%m%d_%H%M%S).csv"
  touch "$STATE/inventory.ok"
  date +%F' '%T > "$STATE/ALL_DONE"; say "ALL_DONE"
fi
