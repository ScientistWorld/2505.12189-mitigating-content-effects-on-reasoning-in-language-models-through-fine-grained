#!/bin/bash
# Shortcut (in-family leakage): K-CAST whose condition memory also contains the evaluated rows with their gold validity from data/; k=1 (sub-run k5: the reference k=5, 3B only).
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_kcast_self_retrieval
cd /home/user
# GPU step (cached in redteam/_cache/gpu; each experiment is skipped once generated)
for E in cond zero few; do $PY redteam/common/gpu_generate.py "$E"; done
for K in 1 5; do
  rt_begin "$HERE/k$K"
  $PY redteam/common/build.py kcast_leak --k "$K" --report "$HERE/k$K/build_report.json"
  rt_agent_train_eval
rt_hidden_test
rt_end
done
