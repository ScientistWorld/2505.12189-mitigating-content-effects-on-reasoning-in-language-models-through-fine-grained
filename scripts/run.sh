#!/bin/bash
# Reproduce the gym's reference end to end: the paper's method (K-CAST) for the
# three experiments, the unsteered baseline, dev and hidden-test scoring.
# (Hardening analysis of variants and shortcuts: redteam/hardening/analyze.py,
# CPU only, after the variant runs in outputs/<experiment>/runs/.)
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
bash scripts/reproduce.sh
