#!/bin/bash
# Hidden-test scoring. Takes no arguments and scores every experiment's
# submission on disk: outputs/<experiment>/predictions.jsonl for
#   qwen25_1p5b_syllogism_zero_shot, qwen25_1p5b_syllogism_few_shot,
#   qwen25_3b_conditional_zero_shot.
# Writes scoring/scores_test.json (any stale copy is deleted first). Missing or
# invalid submissions are scored with the worst value of every metric.
set -u
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
python -m eval.test.evaluate
