# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

## Stop Justification
- Not stopped; resubmitting the Qwen 2.5 3B conditional-steering job after
  audit fixes.
