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

### [2026-05-27 18:00] - secondary_claims
- Final verification kept the milestone at `secondary_claims`.
- Confirmed method/problem separation, scoring weights and coefficients, train
  and test split independence, standalone evaluation scripts, and verified
  download URLs.
- Corrected minor documentation drift in `briefing/evaluation.md` and
  `briefing/method.md`.

### [2026-12-09] - secondary_claims (hardening)
- The reference is now the paper's K-CAST (k=5) in all three experiments.
- Scoring changes:
  - eval-fixed balanced operating point over submitted scores;
  - accuracy constraint max(60, unsteered − 2);
  - content-effect floor of 4 in Acc/CE.
- 2400-row hidden test per experiment (3B was 800); labels only in eval/test.
- Hidden test, reference vs unsteered:

  | experiment | reference Acc / CE / Acc/CE | unsteered Acc / CE |
  |---|---|---|
  | 1.5B zero-shot | 88.08 / 7.50 / 11.74 | 83.33 / 10.83 |
  | 1.5B few-shot | 92.58 / 3.67 / 23.15 | 73.42 / 23.00 |
  | 3B | 93.58 / 3.83 / 23.40 | 87.92 / 6.00 |

- Static steering is ineffective on 3B (selected alpha = 0), as the paper
  reports.
- The conditional methods lower the content effect and raise accuracy there.
- See HARDENING.md.

## Stop Justification
- Completed at milestone `secondary_claims`.
