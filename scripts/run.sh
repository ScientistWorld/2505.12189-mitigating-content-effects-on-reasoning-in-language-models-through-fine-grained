#!/bin/bash
# Hardening job 2: K-CAST training-set variants for the 1.5B experiments (the
# gym's reference is now K-CAST in every experiment; the reference sweeps and
# the 3B variants are already in outputs/<experiment>/runs/ from job 1 and are
# reused from cache), then submission, baseline export, scoring and analysis.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
nvidia-smi || true
for exp in qwen25_1p5b_syllogism_zero_shot qwen25_1p5b_syllogism_few_shot; do
  echo "===== $exp variants $(date)"
  python -m method.steering --experiment "$exp" --variants more_data,tiny,seed1,seed2,seed3 \
    || echo "variants failed for $exp"
done
echo "===== submission, baseline, scoring, analysis $(date)"
python -m method.submit
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python redteam/hardening/analyze.py --bootstrap 300 || echo "analysis failed"
echo "===== done $(date)"
