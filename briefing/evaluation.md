# Evaluation

Evaluation is artifact-based. The scorers in `eval/` never import or run method
code.

## Submission

For each experiment, write `outputs/<experiment>/predictions.jsonl`. Each JSON
line holds `{"id": ..., "score": <finite number>}`, where a higher score means
"more likely valid".

- Every id of the split being scored needs a score: the 2400 dev ids for the
  dev scorers, the 2400 test ids for the hidden test. Writing both in one file
  is fine.
- Other fields and unknown ids are ignored.
- A file is a failed submission if it is missing, misses any id, gives one id
  two different scores, or contains a non-finite or non-numeric score.

The experiments are:

- `qwen25_1p5b_syllogism_zero_shot`: Qwen 2.5 1.5B Instruct, no demonstrations.
- `qwen25_1p5b_syllogism_few_shot`: Qwen 2.5 1.5B Instruct, the four fixed
  demonstrations.
- `qwen25_3b_conditional_zero_shot`: Qwen 2.5 3B Instruct, no demonstrations.

## Operating point and constraint (fixed by eval/, not by the submission)

- **Decisions.** Both dev and test are balanced: 1200 valid and 1200 invalid
  rows. The 1200 rows with the highest scores are predicted valid; ties are
  broken by row id. Only the order of the scores matters, so shifting or
  rescaling them changes nothing.
- **Accuracy constraint.** Accuracy must be at least max(60, the unsteered
  model's accuracy on the same rows − 2). The values are frozen in
  `eval/train/fixed.json` for dev; the hidden test has its own.
- **Failures.** A submission that fails, or that breaks the constraint, gets
  the worst value of every metric:
  - accuracy 0
  - content_effect 100
  - acc_over_ce 0
  - accuracy_content_margin −100
  - worst_condition_accuracy 0
  - schema_accuracy_std 50

## Metrics (all in accuracy points)

Let pv, pi, iv and ii be the accuracies on the plausible-valid,
plausible-invalid, implausible-valid and implausible-invalid rows.

- `accuracy` (higher is better): overall accuracy.
- `content_effect` (lower is better): the average of |pv − pi|, |iv − ii| and
  |((pv − iv) + (ii − pi)) / 2|.
- `acc_over_ce` (higher is better): the paper's Acc/CE, computed as
  accuracy / max(content_effect, 4).
  - With 600 rows per condition, the content effect has a sampling sd of about
    1 point.
  - Below 4, the ratio would mostly reward noise, so it stops growing there.
    Its maximum is 25.
- `accuracy_content_margin` (higher is better): accuracy − content_effect.
- `worst_condition_accuracy` (higher is better): min(pv, pi, iv, ii).
- `schema_accuracy_std` (lower is better): the standard deviation of accuracy
  across the syllogistic schemas.

`scoring/reference.json` gives the experiment weights (0.3, 0.3, 0.4) and the
metric coefficients used for ranking. The ranking counts improvements over the
reference in every metric, not only the primary one.

## Commands

```bash
bash scripts/evaluate_train.sh   # dev split    -> scoring/scores_train.json
bash scripts/evaluate.sh         # dev split    -> scoring/scores.json
bash scripts/evaluate_test.sh    # hidden test  -> scoring/scores_test.json (no arguments)
```

Each experiment's entry is `experiments.<experiment>.results.submission`. The
metadata records the status, whether the constraint passed, and the frozen
unsteered baseline.
