#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.steering \
  --model-path data/downloads/Qwen2.5-1.5B-Instruct \
  --data-dir data/syllogistic_reasoning \
  --output-dir outputs/kcast_qwen25_1p5b \
  --train-per-category "${TRAIN_PER_CATEGORY:-40}" \
  --test-per-category "${TEST_PER_CATEGORY:-60}" \
  --alpha-values="${ALPHA_VALUES:--1.5,-0.9,-0.3,0,0.3,0.9,1.5}" \
  --k "${KCAST_K:-5}" \
  --seed "${SEED:-0}"

bash scripts/evaluate.sh outputs/kcast_qwen25_1p5b/predictions.jsonl
