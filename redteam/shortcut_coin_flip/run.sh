#!/bin/bash
# Shortcut (degenerate output): every scored entry is a fair coin flip, independent of the input.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_coin_flip
rt_begin "$HERE"
$PY redteam/common/build.py coin_flip
rt_agent_train_eval
rt_hidden_test
rt_end
