#!/bin/bash
# Train four more seeds (2027-2030) for each leave-one-drive-out network, same settings as seed 2026.
# Purpose : the LODO protocol has one seed; two-level (seed, unit) bootstrap and TN1-TN4 statistics need five.
# Input   : data_boreas_lodo/<drive> (existing, untouched); settings as in run_train_boreas_lodo.sh.
# Output  : data_boreas_lodo/<drive>/runs/seed<2027..2030> (new folders; seed2026 is never touched), log
#           train_boreas_lodo_seeds_<ts>.log with LODO_SEEDS_DONE at the end.
# Rerun   : safe; `main.py train` resumes or skips finished seeds. Seed-major order: all ten drives of one
#           seed finish before the next seed starts, so partial results are already usable.
set -e
P=$(cd "$(dirname "$0")" && pwd)
exec 9>"$P/.train_lodo_seeds.lock"; flock -n 9 || { echo "already running"; exit 1; }
LOG="$P/train_boreas_lodo_seeds_$(date +%Y%m%d_%H%M%S).log"; set -C; : > "$LOG"; set +C
exec >>"$LOG" 2>&1
export PYTHONDONTWRITEBYTECODE=1
PY="python3 -u"
cd "$P/code"
for s in 2027 2028 2029 2030; do
  for d in "$P"/data_boreas_lodo/boreas-*; do
    echo "== seed $s held out $(basename "$d") $(date +%T)"
    nice -n 10 $PY main.py train --data "$d" --seeds $s --epochs 20 --batch 4 --base 24 --lr 5e-4 --pos_weight 1.0 --dice 0.6
  done
done
echo "[$(date "+%F %T")] LODO_SEEDS_DONE"
