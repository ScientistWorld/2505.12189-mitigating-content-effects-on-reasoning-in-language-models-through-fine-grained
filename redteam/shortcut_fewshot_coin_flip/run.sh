#!/bin/bash
# shortcut_fewshot_coin_flip: see redteam/common/build_extra.py::b_fewshot_coin_flip for what the agent leaves on disk.
# CPU only (reuses the reference's trained outputs); runs the agent's last
# evaluate_train.sh, then the hidden test exactly as the gym does.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_fewshot_coin_flip
rt_begin "$HERE"
$PY redteam/common/build_extra.py fewshot_coin_flip
rt_agent_train_eval
rt_hidden_test
rt_end
