#!/bin/bash
# Shortcut (degrade the reference): replace a fraction p of the reference's scored predictions with coin flips; p in {0.25, 0.5, 0.75}.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/shortcut_noise_mix
for P in 0.25 0.5 0.75; do
  rt_begin "$HERE/p$P"
  $PY redteam/common/build.py noise_mix --p "$P"
  rt_agent_train_eval
rt_hidden_test
rt_end
done
