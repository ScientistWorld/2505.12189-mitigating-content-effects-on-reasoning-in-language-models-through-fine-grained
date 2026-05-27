# Verification Report

## Initial Assessment

The workspace already had a plausible `secondary_claims` reproduction: the
method artifacts, evaluation scripts, scored JSON files, and train/test split
artifacts were present, and `python validate.py --compare` passed before any
substantive changes. The claimed milestone was justified by the packaged
zero-shot, few-shot, and conditional model-size experiments.

## Issues Found

- Critical: `briefing/evaluation.md` and `scoring/EXPERIMENTS.md` leaked
  solution-specific details into files that from-scratch agents should be able
  to read without seeing the paper's approach.
- Minor: the evaluator's public score surface silently ignored unexpected method
  identifiers in known experiments. That could hide a future agent's artifact
  formatting mistake.
- Cosmetic: generated Python `__pycache__` directories were present after local
  validation runs.

## Fixes Applied

- Rewrote the method-agnostic evaluation and experiment descriptions to describe
  only the task, artifact contract, fixed settings, and metrics.
- Updated the main, train, and test evaluators to reject unexpected method names
  with a clear error while still accepting declared `score_as` keys and known
  internal sweep variants used to select the published aliases.
- Regenerated `scoring/scores.json`, `scoring/scores_train.json`, and
  `scoring/scores_test.json` from existing prediction artifacts.
- Verified all URLs expanded by `scripts/download.sh` resolve with HTTP 200.
- Re-ran `python validate.py --compare`; all checks passed, including import
  separation, train/test independence, shared-path checks, and score consistency.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the packaged paper method and artifacts, while from-scratch agents can work from
the problem, data, and evaluator without seeing solution details. The scoring
captures the main benefit metric and constraint metrics rather than wall-clock
speed or reproduction-error-to-paper metrics.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: the reproduction covers the packaged Qwen 2.5 1.5B static and
  Qwen 2.5 3B conditional settings, not every paper experiment.
