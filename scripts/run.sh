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

export TRAIN_PER_CATEGORY="${TRAIN_PER_CATEGORY:-200}"
export TEST_PER_CATEGORY="${TEST_PER_CATEGORY:-200}"
export ALPHA_VALUES="${ALPHA_VALUES:-0,0.3,0.6,0.9,1.2,1.5,1.8,2.1}"
export KCAST_K="${KCAST_K:-5}"
export SEED="${SEED:-0}"
export PROMPT_MODE="${PROMPT_MODE:-zero_shot}"
export MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-3B-Instruct}"
export MODEL_NAME="${MODEL_NAME:-qwen25_3b}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/conditional_qwen25_3b}"

bash scripts/method.sh

PREDICTIONS=("$OUTPUT_DIR/predictions.jsonl")
if [ -s outputs/kcast_qwen25_1p5b/predictions.jsonl ]; then
  PREDICTIONS+=("outputs/kcast_qwen25_1p5b/predictions.jsonl")
fi
if [ -s outputs/kcast_qwen25_1p5b_fewshot/predictions.jsonl ]; then
  PREDICTIONS+=("outputs/kcast_qwen25_1p5b_fewshot/predictions.jsonl")
fi

bash scripts/evaluate.sh "${PREDICTIONS[@]}"
python validate.py --compare
