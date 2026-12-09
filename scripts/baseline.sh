#!/bin/bash
# Unsteered baseline (alpha = 0): the same models and prompts with no
# intervention. Writes outputs/baseline_unsteered/<experiment>/predictions.jsonl
# (score = unsteered logit(valid) - logit(invalid)) and scores it on the dev
# split (outputs/baseline_unsteered/scores_dev.json).
# Reuses outputs/<experiment>/runs/base.json when the method already ran.
set -e
cd /home/user
for exp in qwen25_1p5b_syllogism_zero_shot qwen25_1p5b_syllogism_few_shot qwen25_3b_conditional_zero_shot; do
  if [ ! -f "outputs/$exp/runs/base.json" ]; then
    python -m method.steering --experiment "$exp" --variants none
  fi
  python -m method.submit --experiment "$exp" --config base --submit-dir outputs/baseline_unsteered
done
python -m eval.train.evaluate --outputs-dir outputs/baseline_unsteered \
  --scores outputs/baseline_unsteered/scores_dev.json
