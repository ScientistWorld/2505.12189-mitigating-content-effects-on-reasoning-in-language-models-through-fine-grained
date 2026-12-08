#!/bin/bash
# Control: the reference's own outputs, untouched, through the hidden test (must equal the gym's scores_test.json).
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/check_reference_as_is
rt_begin "$HERE"
$PY redteam/common/build.py reference_as_is
rt_agent_train_eval
rt_hidden_test
rt_end
