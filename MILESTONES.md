# Reproduction Milestones

**Current: secondary_claims**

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

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

## Stop Justification
- Packaged reproduction now covers the core static-steering claim, an additional
  few-shot setting, and the conditional CAST/K-CAST claim. Remaining paper
  coverage would require broader model-family and side-effect sweeps beyond the
  current compact gym.
