#!/bin/bash
# Standard evaluation entry point: scores every experiment's submission
# (outputs/<experiment>/predictions.jsonl) on the labelled dev split and writes
# scoring/scores.json. Self-contained in eval/ (never imports method/).
# Optional: --outputs-dir DIR to score another outputs root.
set -e
cd /home/user
mkdir -p scoring
python -m eval.train.evaluate --scores scoring/scores.json "$@"
