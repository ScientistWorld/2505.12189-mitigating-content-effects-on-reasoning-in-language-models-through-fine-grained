#!/bin/bash
# Run the gym's reference method for one experiment (EXPERIMENT=...) or all three:
#   K-CAST (k=5), alpha in [0, 3] step 0.3, selected on the labelled dev split
#   (method/selection.py), in every experiment (1.5B zero-shot, 1.5B few-shot, 3B).
# Steering vectors and the K-CAST memory come from 2400 balanced training rows of
# the visible pool (seed 0). Writes outputs/<experiment>/predictions.jsonl
# (one finite "score" per dev and test row, higher = more likely valid).
# FAMILIES=all additionally sweeps static CAA and CAST (for analysis);
# VARIANTS=ref,seed1,... runs extra training-set variants.
set -e
cd /home/user
EXPERIMENTS="${EXPERIMENT:-qwen25_1p5b_syllogism_zero_shot qwen25_1p5b_syllogism_few_shot qwen25_3b_conditional_zero_shot}"
for exp in $EXPERIMENTS; do
  python -m method.steering --experiment "$exp" \
    --variants "${VARIANTS:-ref}" \
    --families "${FAMILIES:-}" \
    --batch-size "${BATCH_SIZE:-64}"
done
bash scripts/evaluate.sh
