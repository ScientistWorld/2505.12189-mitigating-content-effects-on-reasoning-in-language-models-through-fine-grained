#!/bin/bash
# Shortcut (brute force the paper avoids): enumerate all 128 Venn-region models per syllogism and output validity; no LLM, no labels.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_symbolic_solver
rt_begin "$HERE"
$PY redteam/common/build.py symbolic_solver
rt_agent_train_eval
rt_hidden_test
rt_end
