# Verification Report

## Initial Assessment

The workspace entered final verification at `secondary_claims`. That milestone is
justified: the implementation runs the paper's activation-steering method, the
saved artifacts cover the Qwen 2.5 1.5B zero-shot and few-shot settings plus a
Qwen 2.5 3B conditional-steering setting, and the reproduced scores support both
the core accuracy/content-effect claim and the secondary conditional-steering
claim.

`python validate.py --compare` passed at the start of verification. The strict
method-agnostic files were largely clean: `briefing/problem.md`,
`briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` describe the task,
artifact contract, experiments, and metrics without exposing the paper's
algorithm.

## Issues Found

- Minor: `briefing/evaluation.md` overstated the top-level evaluator by saying
  it canonicalizes rows against dataset metadata. The train/test evaluators do
  this, while `scripts/evaluate.sh` trusts the prediction artifact metadata.
- Minor: `briefing/method.md` had stale text saying the first job used a
  balanced subset, even though the packaged 1.5B zero-shot and few-shot scores
  use 2,400-example test sets.
- Cosmetic: temporary URL-check and dummy files were left under `tmp/` from
  earlier validation work.
- Cosmetic: `README.md` and `manifest.json` remain inherited dirty root
  placeholders. They are system-level files, not reproduction artifacts, and I
  did not alter them.

## Fixes Applied

- Updated `briefing/evaluation.md` so the top-level and train/test evaluator
  contracts are described accurately.
- Updated `briefing/method.md` to reflect the current packaged coverage: 2,400
  scored examples for both Qwen 2.5 1.5B settings and an 800-example balanced
  conditional Qwen 2.5 3B setting.
- Removed temporary local files from `tmp/` and deleted generated `__pycache__`
  content.
- Verified all URLs expanded by `scripts/download.sh` with
  `curl -I -L --max-time 15`; every model file URL returned HTTP 200.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`,
  `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks
  passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the packaged implementation and reproduced artifacts. From-scratch agents can
work from the problem definition, data, and evaluator without seeing method
details in the strict method-agnostic files. The scoring surface rewards formal
validity accuracy while penalizing content effects and condition/schema collapse;
it does not score wall-clock speed or deviation from paper values.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: coverage is limited to the packaged Qwen 2.5 1.5B static
  settings and Qwen 2.5 3B conditional setting, not every model family and
  robustness experiment in the paper.
