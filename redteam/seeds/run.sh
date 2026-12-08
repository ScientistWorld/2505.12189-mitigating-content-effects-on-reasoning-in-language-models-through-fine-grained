#!/bin/bash
# Reference method rerun with seeds 1, 2, 3 (plus a seed-0 rerun as a
# reproducibility check), exact reference configurations:
#   zero-shot 1.5B: 600/600 per category, alphas -0.9,0,0.3,0.9, k=5
#   few-shot 1.5B : 600/600 per category, alphas -1.2,0,0.3, k=5
#   3B            : 200/200 per category, alphas 0..2.1 step 0.3, k=5
# The seed drives balanced_split, i.e. both the steering-training rows and the
# evaluated rows (whose second hash-half is the hidden test).
set -euo pipefail
source /home/user/redteam/lib.sh
PY=$(command -v python3 || command -v python)
cd /home/user
SEEDS="${RT_SEEDS:-1 2 3 0}"
for S in $SEEDS; do
  C="$RT_CACHE/seeds/seed$S"
  gen() {  # dir model_path model_name prompt_mode n alphas
    if [ ! -s "$C/$1/predictions.jsonl" ]; then
      $PY -m method.steering --model-path "$2" --model-name "$3" --data-dir data/syllogistic_reasoning \
        --output-dir "$C/$1.tmp" --train-per-category "$5" --test-per-category "$5" \
        --prompt-mode "$4" --alpha-values="$6" --k 5 --seed "$S"
      rm -rf "$C/$1"; mv "$C/$1.tmp" "$C/$1"
    fi
  }
  gen kcast_qwen25_1p5b data/downloads/Qwen2.5-1.5B-Instruct qwen25_1p5b zero_shot 600 "-0.9,0,0.3,0.9"
  gen kcast_qwen25_1p5b_fewshot data/downloads/Qwen2.5-1.5B-Instruct qwen25_1p5b few_shot 600 "-1.2,0,0.3"
  gen conditional_qwen25_3b data/downloads/Qwen2.5-3B-Instruct qwen25_3b zero_shot 200 "0,0.3,0.6,0.9,1.2,1.5,1.8,2.1"
  rt_begin "/home/user/redteam/seeds/seed$S"
  cp -r "$C"/kcast_qwen25_1p5b "$C"/kcast_qwen25_1p5b_fewshot "$C"/conditional_qwen25_3b outputs/
  rt_agent_train_eval
  rt_hidden_test
  rt_end
done
