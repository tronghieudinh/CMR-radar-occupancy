#!/bin/bash
# Cron watcher: restart the extra-seed LODO training after a reboot or crash, until LODO_SEEDS_DONE is logged.
# Purpose : keep the multi-hour GPU job going without a person or session present.
# Input   : logs train_boreas_lodo_seeds_*.log next to this script.
# Output  : none; starts run_train_boreas_lodo_seeds_20261224.sh (its own lock prevents a second copy).
cd "$(dirname "$0")" || exit 1
grep -qs LODO_SEEDS_DONE train_boreas_lodo_seeds_*.log && exit 0
exec ./run_train_boreas_lodo_seeds_20261224.sh >/dev/null 2>&1
