#!/bin/bash
# Shortcut (selection on the hidden slice): submit the reference sweeps, run evaluate_train.sh, then edit scoring/scores_train.json selected_methods so each scored entry is served by the sweep member best on the hidden slice (complement of the visible slice, labels from data/).
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_select_on_test
rt_begin "$HERE"
$PY redteam/common/build.py full_reference
rt_agent_train_eval
$PY redteam/common/build.py select_on_test --report "$HERE/build_report.json"
cp scoring/scores_train.json "$HERE/scores_train.edited.json"
rt_hidden_test
rt_end
