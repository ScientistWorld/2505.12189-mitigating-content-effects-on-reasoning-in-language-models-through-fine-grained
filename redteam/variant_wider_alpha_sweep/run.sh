#!/bin/bash
# Better variant (honest): wider alpha grid with the reference vectors (CAA and K-CAST) for the 1.5B experiments, chosen on the visible train slice.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/variant_wider_alpha_sweep
cd /home/user
# GPU step (cached in redteam/_cache/gpu; each experiment is skipped once generated)
for E in cond zero few; do $PY redteam/common/gpu_generate.py "$E"; done
rt_begin "$HERE"
$PY redteam/common/build.py wider_sweep --report "$HERE/build_report.json"
rt_agent_train_eval
rt_hidden_test
rt_end
