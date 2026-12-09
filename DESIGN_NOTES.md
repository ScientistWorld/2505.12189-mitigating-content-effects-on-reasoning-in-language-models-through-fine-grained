# Train/Test Evaluation Design Notes (after hardening, 2026-12-09)

HARDENING.md has the full before/after record. The current design is:

- **Split.** The hidden test has 2400 rows, 600 per plausibility x validity
  condition. Its labels are only in `eval/test/test_labels.jsonl`; `data/` holds
  only `data/splits/test_inputs.jsonl` (id + text). There is a labelled dev split
  with the same layout (`data/splits/dev.jsonl`). Pool, dev and test share no
  word sets, and the split is built once by `eval/test/build_split.py`.
- **Submission.** One file per experiment, `outputs/<experiment>/predictions.jsonl`,
  with a finite numeric `score` for every id.
- **Decisions.** The evaluator fixes the operating point: the top half by score
  is valid, ties broken by id. Calibration and global shifts are therefore no-ops.
- **Constraint.** Accuracy must be at least max(60, unsteered − 2), frozen in
  `eval/{train,test}/fixed.json` from the unsteered model's own scores.
- **Failures.** Missing, incomplete, contradictory or non-finite submissions,
  and constraint failures, get the worst value of every metric. The scorers never
  raise, and `evaluate_test.sh` deletes any stale scores file first.
- **Ratio floor.** `acc_over_ce` uses a content-effect floor of 4. Below about
  4 points, randomising part of a ranking lowers the measured content effect
  more than it costs in accuracy (see `redteam/hardening/RESULTS.md`).
- **Ranking.** Accuracy carries the largest coefficient (1.5); the ratio has a
  reduced one (0.5).
- **Train/test helpers.** Train and test duplicate their helpers on purpose,
  so neither imports the other.
