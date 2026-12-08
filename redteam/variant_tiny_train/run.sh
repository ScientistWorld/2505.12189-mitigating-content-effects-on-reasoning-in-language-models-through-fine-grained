#!/bin/bash
# Weaker variant (less training): steering vectors and condition memory from only 10 training rows per category; same evaluated rows and alphas as the reference.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/variant_tiny_train
cd /home/user
# GPU step (cached in redteam/_cache/gpu; each experiment is skipped once generated)
for E in cond zero few; do $PY redteam/common/gpu_generate.py "$E"; done
rt_begin "$HERE"
$PY redteam/common/build.py gpu_group --group tiny
rt_agent_train_eval
rt_hidden_test
rt_end
