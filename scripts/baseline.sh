#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

TRAIN_PER_CATEGORY="${TRAIN_PER_CATEGORY:-40}" \
TEST_PER_CATEGORY="${TEST_PER_CATEGORY:-60}" \
ALPHA_VALUES="0" \
python -m method.steering \
  --model-path data/downloads/Qwen2.5-1.5B-Instruct \
  --data-dir data/syllogistic_reasoning \
  --output-dir outputs/qwen25_1p5b_base \
  --train-per-category "$TRAIN_PER_CATEGORY" \
  --test-per-category "$TEST_PER_CATEGORY" \
  --alpha-values "0" \
  --seed "${SEED:-0}"

bash scripts/evaluate.sh outputs/qwen25_1p5b_base/predictions.jsonl
