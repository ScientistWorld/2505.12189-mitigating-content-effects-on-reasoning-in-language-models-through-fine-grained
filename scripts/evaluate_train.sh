#!/bin/bash
# Visible dev-split scoring, same contract as the hidden test: scores
# outputs/<experiment>/predictions.jsonl for every experiment on the labelled
# dev split and writes scoring/scores_train.json.
# Optional: --outputs-dir DIR (score another outputs root), --scores FILE.
set -e
cd /home/user
mkdir -p scoring
python -m eval.train.evaluate "$@"
