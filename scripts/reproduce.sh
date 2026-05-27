#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

MODEL_PATH=data/downloads/Qwen2.5-1.5B-Instruct \
MODEL_NAME=qwen25_1p5b \
OUTPUT_DIR=outputs/kcast_qwen25_1p5b \
PROMPT_MODE=zero_shot \
TRAIN_PER_CATEGORY=600 \
TEST_PER_CATEGORY=600 \
ALPHA_VALUES=-1.5,-0.9,-0.3,0,0.3,0.9,1.5 \
bash scripts/method.sh

MODEL_PATH=data/downloads/Qwen2.5-1.5B-Instruct \
MODEL_NAME=qwen25_1p5b \
OUTPUT_DIR=outputs/kcast_qwen25_1p5b_fewshot \
PROMPT_MODE=few_shot \
TRAIN_PER_CATEGORY=600 \
TEST_PER_CATEGORY=600 \
ALPHA_VALUES=-1.2,0,0.3 \
bash scripts/method.sh

MODEL_PATH=data/downloads/Qwen2.5-3B-Instruct \
MODEL_NAME=qwen25_3b \
OUTPUT_DIR=outputs/conditional_qwen25_3b \
PROMPT_MODE=zero_shot \
TRAIN_PER_CATEGORY="${TRAIN_PER_CATEGORY_3B:-200}" \
TEST_PER_CATEGORY="${TEST_PER_CATEGORY_3B:-200}" \
ALPHA_VALUES=0,0.3,0.6,0.9,1.2,1.5,1.8,2.1 \
bash scripts/method.sh

bash scripts/evaluate.sh \
  outputs/kcast_qwen25_1p5b/predictions.jsonl \
  outputs/kcast_qwen25_1p5b_fewshot/predictions.jsonl \
  outputs/conditional_qwen25_3b/predictions.jsonl
