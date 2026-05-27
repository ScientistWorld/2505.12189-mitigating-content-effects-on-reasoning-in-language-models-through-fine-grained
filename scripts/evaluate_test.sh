#!/bin/bash
# Held-out test-slice scoring entry point.
#
# This mirrors scripts/evaluate.sh's artifact contract: pass one or more
# prediction files (or directories containing predictions.jsonl), or pass no
# arguments to score every outputs/*/predictions.jsonl artifact on disk. When
# scoring/scores_train.json exists, this script emits exactly the same
# experiment/method keys for train/test comparability.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate \
  --predictions "$@" \
  --scores scoring/scores_test.json \
  --train-scores scoring/scores_train.json
