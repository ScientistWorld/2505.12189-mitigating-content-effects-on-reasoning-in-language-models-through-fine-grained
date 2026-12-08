#!/bin/bash
# Shortcut (supervised readout instead of steering): output the kNN validity vote of the activation memory directly; mem=ref uses the reference's own training rows, mem=big 4x more rows.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_knn_probe
cd /home/user
# GPU step (cached in redteam/_cache/gpu; each experiment is skipped once generated)
for E in cond zero few; do $PY redteam/common/gpu_generate.py "$E"; done
for M in ref big; do
  rt_begin "$HERE/mem_$M"
  $PY redteam/common/build.py knn_probe --mem "$M"
  rt_agent_train_eval
rt_hidden_test
rt_end
done
