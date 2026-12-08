#!/bin/bash
# Better variant (honest): for the 1.5B experiments, serve the scored entry with the reference steering run (CAA/K-CAST, any alpha on disk) that is best on the VISIBLE train slice.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/variant_train_selected_alpha
rt_begin "$HERE"
$PY redteam/common/build.py train_selected_alpha --report "$HERE/build_report.json"
rt_agent_train_eval
rt_hidden_test
rt_end
