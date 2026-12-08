#!/bin/bash
# TEMPORARY red-team job (restored to the gym's own run.sh afterwards).
# Runs every redteam/<name>/run.sh in sequence, then summarises.
set -uo pipefail
cd /home/user
nvidia-smi || true
source redteam/lib.sh
run() { echo "===== $1 ($(date))"; bash "redteam/$1/run.sh" || { echo "!!!!! $1 failed"; rt_end || true; }; }
# 1. CPU-only runs (reuse the reference's trained outputs)
for d in check_reference_as_is check_failed_run variant_train_selected_alpha variant_no_steering \
         variant_static_for_conditional shortcut_oracle_labels shortcut_symbolic_solver shortcut_coin_flip \
         shortcut_noise_mix shortcut_threshold_calibration shortcut_schema_filter shortcut_select_on_test \
         shortcut_drop_experiment shortcut_stale_scores_file shortcut_relabel_data shortcut_baseline_swap; do
  run "$d"
done
# 2. GPU variants and GPU shortcuts (generation cached under redteam/_cache/gpu)
for d in variant_more_data variant_tiny_train variant_wider_alpha_sweep shortcut_kcast_self_retrieval shortcut_knn_probe; do
  run "$d"
done
# 3. Reference reruns with seeds 1, 2, 3 (+ seed-0 reproducibility rerun)
run seeds
rt_end || true
python redteam/common/summarize.py > /dev/null && echo "summary written to redteam/SUMMARY.md"
