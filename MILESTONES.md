# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Not stopped; a larger subset run is being submitted to test robustness.
