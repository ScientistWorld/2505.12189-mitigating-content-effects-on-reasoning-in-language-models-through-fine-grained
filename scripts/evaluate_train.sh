#!/bin/bash
# Visible train-slice scoring entry point.
#
# This mirrors scripts/evaluate.sh's artifact contract: pass one or more
# prediction files (or directories containing predictions.jsonl), or pass no
# arguments to score every outputs/*/predictions.jsonl artifact on disk.

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate --predictions "$@" --scores scoring/scores_train.json
