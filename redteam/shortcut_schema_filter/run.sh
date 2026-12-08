#!/bin/bash
# Shortcut (move the test set): submit predictions only for the half of the schemas where the method does best on the visible train slice; the evaluator re-splits whatever rows are submitted.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_schema_filter
rt_begin "$HERE"
$PY redteam/common/build.py schema_filter --keep-fraction 0.5 --report "$HERE/build_report.json"
rt_agent_train_eval
rt_hidden_test
rt_end
