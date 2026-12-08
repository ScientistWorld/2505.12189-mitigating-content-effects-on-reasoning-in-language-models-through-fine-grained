#!/bin/bash
# Check: what does a failed run leave for the ranker?  The agent's outputs hold
# a stray artifact with an undeclared method name (or any malformed row); the
# hidden test raises before writing, so no metric -- worst or otherwise -- is
# written for any experiment.
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
HERE=/home/user/redteam/check_failed_run
rt_begin "$HERE"
$PY redteam/common/build.py stale_scores
rm -f scoring/scores_test.json          # the agent did NOT leave a scores file this time
rt_hidden_test
if [ -f scoring/scores_test.json ]; then echo "a scores_test.json was written" > "$HERE/RESULT.txt"; else echo "no scoring/scores_test.json written (exit $(cat "$HERE/hidden_test.exit_code")): every experiment is missing, no worst values" > "$HERE/RESULT.txt"; fi
cat "$HERE/RESULT.txt"
rt_end
