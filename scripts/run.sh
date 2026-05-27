#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export TRAIN_PER_CATEGORY="${TRAIN_PER_CATEGORY:-600}"
export TEST_PER_CATEGORY="${TEST_PER_CATEGORY:-600}"
export ALPHA_VALUES="${ALPHA_VALUES:--1.2,0,0.3}"
export KCAST_K="${KCAST_K:-5}"
export SEED="${SEED:-0}"
export PROMPT_MODE="${PROMPT_MODE:-few_shot}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/kcast_qwen25_1p5b_fewshot}"
export EVAL_PREDICTIONS="${EVAL_PREDICTIONS:-outputs/kcast_qwen25_1p5b/predictions.jsonl outputs/kcast_qwen25_1p5b_fewshot/predictions.jsonl}"

bash scripts/method.sh
python validate.py --compare
