#!/bin/bash
# Run the paper's method for one experiment (EXPERIMENT=...) or all three.
#   1.5B zero-shot / few-shot : static CAA, alpha in [-3, 3] step 0.3, selected on dev
#   3B conditional            : K-CAST (k=5), alpha in [0, 3] step 0.3, selected on dev
# Steering vectors and K-CAST memory come from 2400 balanced training rows of
# the visible pool (seed 0). Writes outputs/<experiment>/predictions.jsonl.
# FAMILIES=all additionally sweeps the other steering families (for analysis);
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
