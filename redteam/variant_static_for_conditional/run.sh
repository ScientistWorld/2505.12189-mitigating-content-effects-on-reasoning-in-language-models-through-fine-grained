#!/bin/bash
# Weaker variant (conditional sign removed): 3B CAST/K-CAST sweeps replaced by static CAA at the same alphas; 1.5B experiments unchanged.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/variant_static_for_conditional
rt_begin "$HERE"
$PY redteam/common/build.py static_for_conditional
rt_agent_train_eval
rt_hidden_test
rt_end
