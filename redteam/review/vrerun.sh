#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (data/downloads and shared/models bound read-only).
cd /home/user
# copy 1: stored submissions through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: apply vsteering_patch.diff (variants vref_s4, vmore_s4, vprobe_shuffled), run them, then the hardening analysis
for exp in qwen25_1p5b_syllogism_zero_shot qwen25_1p5b_syllogism_few_shot qwen25_3b_conditional_zero_shot; do
  python -m method.steering --experiment $exp --variants vref_s4,vmore_s4,vprobe_shuffled
done
python3 redteam/hardening/analyze.py --bootstrap 300 && cp redteam/hardening/RESULTS.md redteam/review/vRESULTS.md
# copy 2: the reference and baseline from scratch (delete outputs/<exp>/runs/{ref,base}.json, summary.json, predictions.jsonl first)
bash scripts/reproduce.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
