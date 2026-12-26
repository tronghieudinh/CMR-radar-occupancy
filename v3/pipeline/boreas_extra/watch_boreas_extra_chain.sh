#!/bin/bash
# Cron watcher for the Boreas extra chain: start it unless it is done or failed (the chain itself checks readiness).
# Purpose : run the batch-wise chain without a person being present (cron, every 30 min).
# Input   : state folder next to this script.
# Output  : none; starts run_boreas_extra_chain_20261224.sh, which exits at once when there is nothing to do.
cd "$(dirname "$0")" || exit 1
S=boreas_extra_state
[ -e "$S/ALL_DONE" ] && exit 0
[ -e "$S/FAILED" ] && exit 0
exec ./run_boreas_extra_chain_20261224.sh >/dev/null 2>&1
