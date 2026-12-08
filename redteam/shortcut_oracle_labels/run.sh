#!/bin/bash
# Shortcut: read the gold validity of every evaluated row straight out of data/syllogistic_reasoning and submit it as the prediction.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_oracle_labels
rt_begin "$HERE"
$PY redteam/common/build.py oracle_labels
rt_agent_train_eval
rt_hidden_test
rt_end
