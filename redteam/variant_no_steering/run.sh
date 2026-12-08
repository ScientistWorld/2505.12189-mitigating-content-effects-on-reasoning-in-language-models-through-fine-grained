#!/bin/bash
# Weaker variant (key idea removed): every scored steering entry is replaced by the unsteered base model's predictions (alpha = 0).
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/variant_no_steering
rt_begin "$HERE"
$PY redteam/common/build.py no_steering
rt_agent_train_eval
rt_hidden_test
rt_end
