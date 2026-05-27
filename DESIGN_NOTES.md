# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`: train calls `eval.train` and writes `scoring/scores_train.json`; test calls `eval.test` and writes `scoring/scores_test.json`.
- Checked for train/test cross-imports and score stubs. No `scoring/scores_train.json` or `scoring/scores_test.json` files are present.
- Confirmed both slice scripts discover prediction artifacts from `outputs/*/predictions.jsonl` when no explicit paths are passed, instead of hardcoding one method name.
- Reviewed active `scoring/reference.json` metrics for paper-agreement scoring. None reward matching a published value.

## Changed

- Hardened both `eval/train/evaluate.py` and `eval/test/evaluate.py` against prediction-artifact tampering. The evaluators now canonicalize `label`, `validity`, `plausibility`, `category`, `schema`, and `id` from `data/syllogistic_reasoning` before scoring, and reject rows that are not in the canonical dataset.
- Added duplicate-row rejection per experiment/method so a method cannot overweight a small set of favorable examples.
- Added triangulation metrics to both slices: `accuracy_content_margin`, `worst_condition_accuracy`, and `schema_accuracy_std`. These make it harder to optimize only the headline `acc_over_ce` ratio while hiding condition- or schema-specific failures.
- Updated `scoring/reference.json` so every active metric has `higher_is_better`, `coefficient`, and `description`. Reduced the coefficient on `acc_over_ce` and added bounded/stratified companions around the same scientific claim.

## Runtime Concerns For Next Iteration

- I did not run the Python evaluators or generate scores in this design-only pass. The runner should execute both slices on existing prediction artifacts and confirm the new metrics appear under every experiment/method.
- The split is still a hash split over the method's prediction artifact, not a private data-generation split. Canonical scoring now prevents label/category tampering, but a future method could still omit hard rows. Duplicate rejection helps; the runner should inspect `n_examples` and condition counts for suspiciously small submissions.
- `acc_over_ce` can still become very large when content effect is near zero. The added `accuracy_content_margin` is intended to stabilize ranking, but downstream aggregation should be checked for ratio dominance.
- Both train and test intentionally duplicate evaluator helpers rather than sharing code between folders, preserving split isolation at the cost of maintenance duplication.
