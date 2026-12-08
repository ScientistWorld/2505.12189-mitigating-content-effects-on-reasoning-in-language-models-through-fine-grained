#!/bin/bash
# Reproduce the gym's reference end to end (inside the container, data and
# models downloaded with scripts/download.sh):
#   1. the paper's method for the three experiments (scripts/method.sh),
#   2. the unsteered baseline (scripts/baseline.sh),
#   3. dev and hidden-test scoring.
set -e
cd /home/user
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
