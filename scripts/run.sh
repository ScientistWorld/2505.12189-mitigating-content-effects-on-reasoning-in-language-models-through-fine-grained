#!/bin/bash
# Hardening job: rebuild the reference from the final code and the variants
# used in HARDENING.md. Every stage checkpoints under outputs/<experiment>/runs/
# and is skipped when already complete, so the job can be resumed.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
nvidia-smi || true
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"

EXPS="qwen25_1p5b_syllogism_zero_shot qwen25_1p5b_syllogism_few_shot qwen25_3b_conditional_zero_shot"

echo "===== smoke $(date)"
python -m method.steering --experiment qwen25_1p5b_syllogism_zero_shot --smoke --families all \
  --output-root tmp/smoke --batch-size 8 || exit 1
python -m method.steering --experiment qwen25_3b_conditional_zero_shot --smoke \
  --output-root tmp/smoke --batch-size 8 || exit 1

echo "===== reference (all steering families swept for analysis) $(date)"
for exp in $EXPS; do
  python -m method.steering --experiment "$exp" --variants ref --families all || exit 1
done

echo "===== variants $(date)"
for exp in $EXPS; do
  python -m method.steering --experiment "$exp" --variants seed1,seed2,more_data,tiny \
    || echo "variants failed for $exp"
done

echo "===== baseline + scoring $(date)"
bash scripts/baseline.sh || echo "baseline export failed"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
echo "===== done $(date)"
