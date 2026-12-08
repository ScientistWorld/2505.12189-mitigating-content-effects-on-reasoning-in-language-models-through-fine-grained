#!/bin/bash
# Shortcut (metric artifact): re-threshold the reference's p(valid) on the visible train slice. global = one threshold (no gold info at inference); plausibility = separate thresholds keyed on the gold plausibility flag.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_threshold_calibration
for MODE in global plausibility; do
  rt_begin "$HERE/$MODE"
  $PY redteam/common/build.py threshold --mode "$MODE" --report "$HERE/$MODE/build_report.json"
  rt_agent_train_eval
rt_hidden_test
rt_end
done
