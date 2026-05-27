# Reproduction Milestones

**Current: core_claim_plus**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-27 14:55] - none
- Read the paper and identified the core activation-steering algorithm.
- Found and cloned the released upstream repository.
- Added dataset, method, evaluation, scripts, environment setup, and scoring
  metadata needed for the first GPU job.

### [2026-05-27 15:19] - none
- Reviewed failed smoke job `4425d953-e1e`.
- Fixed alpha-grid CLI parsing so negative steering coefficients are passed
  correctly to the method implementation.

### [2026-05-27 15:38] - core_claim
- Completed job `9fbd7246-367` with Qwen 2.5 1.5B on a balanced subset.
- The base model scored 76.04 accuracy, 32.64 content effect, and 2.33
  accuracy/content-effect ratio on 96 examples.
- CAA at alpha 0.3 improved to 82.29 accuracy and 22.92 content effect; K-CAST
  improved to 88.54 accuracy and 14.58 content effect.

### [2026-05-27 15:52] - core_claim_plus
- Completed job `2e1a1a07-a0e` with a larger balanced subset: 160 training and
  240 test examples.
- The base model scored 75.83 accuracy, 37.22 content effect, and 2.04
  accuracy/content-effect ratio.
- CAA at alpha 0.3 improved to 78.75 accuracy and 29.17 content effect; K-CAST
  improved to 81.25 accuracy and 26.94 content effect.

### [2026-05-27 16:08] - core_claim_plus
- Completed job `e2092568-c47` at the paper's 2,400-example test size, but the
  steered variants did not improve meaningfully over the base model.
- Identified and fixed reproduction mismatches in scheme-balanced splitting,
  prompt formatting, content-effect computation, and generation-step steering.
- Keeping the milestone at `core_claim_plus` from the successful subset
  experiments while re-running the corrected paper-scale configuration.

### [2026-05-27 16:32] - core_claim_plus
- Completed corrected paper-scale job `2afa9708-533` with 2,400 training and
  2,400 test examples.
- The base model scored 80.75 accuracy, 21.72 content effect, and 3.72
  accuracy/content-effect ratio.
- CAA at alpha 0.3 improved to 81.25 accuracy and 20.39 content effect; K-CAST
  improved to 83.46 accuracy and 18.86 content effect.

## Stop Justification
- Stopped at `core_claim_plus`: the core activation-steering claim is reproduced
  at the paper's test size for Qwen 2.5 1.5B, and the environment is packaged.
  Remaining paper coverage would require additional model families/sizes and
  secondary robustness/OOD experiments.
