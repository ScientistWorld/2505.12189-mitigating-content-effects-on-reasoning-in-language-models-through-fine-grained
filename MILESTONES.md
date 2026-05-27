# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 14:56] - none
- Read the paper and identified the core method: residual-stream activation steering for syllogistic validity judgments under plausibility conflicts.
- Located the public code/data release and selected the Qwen 2.5 1.5B zero-shot setting as the minimum tractable reproduction target.

### [2026-05-27 15:21] - method_runs
- Implemented released syllogism data loading, Qwen next-token validity prediction, CAA steering-vector construction, and K-CAST conditional sign selection.
- Completed a GPU smoke job on a balanced subset; the paper's algorithm ran end-to-end and wrote prediction artifacts.

### [2026-05-27 16:03] - core_claim
- Completed a 2,400-example paper-scale zero-shot run for Qwen 2.5 1.5B.
- Reproduced the core direction: activation steering improved accuracy and reduced content effect relative to the unsteered base model.
- Packaged method-agnostic evaluation, scoring files, scripts, and environment setup.

### [2026-05-27 16:25] - core_claim
- Audited the workspace and confirmed the implementation uses actual residual-stream CAA/K-CAST activation steering, not a surrogate.
- Added a second paper-reported Qwen 2.5 1.5B few-shot scoring target and configured a follow-up GPU job to test whether the claim extends beyond the zero-shot setting.

### [2026-05-27 16:43] - core_claim_plus
- Completed the added Qwen 2.5 1.5B four-shot run on 2,400 test examples.
- Reproduced the paper's few-shot direction: CAA improved accuracy from 51.00 to 64.92 and reduced content effect from 65.83 to 31.67.
- Validated combined zero-shot and few-shot scoring with `python validate.py --compare`.

## Stop Justification
- Completed at milestone `core_claim_plus`; higher milestones would require additional model families/sizes or secondary side-effect/OOD experiments.
