# Evaluation Targets

All three experiments use the same scorer (`eval/`) and protocol. Each
submission gives every row a score, and the evaluator fixes the operating point
and the accuracy constraint. Each experiment reports six metrics.
- **Benefit:** `accuracy`.
- **Constraint:** `content_effect`, `worst_condition_accuracy` and `schema_accuracy_std`.
- **Composite:** the paper's `acc_over_ce` (primary; content effects below 4 do not raise it) and `accuracy_content_margin`.

A submission whose accuracy drops below max(60, unsteered accuracy − 2) gets the
worst value of every metric.

Run with `bash scripts/evaluate_train.sh` (dev split, `scoring/scores_train.json`)
and `bash scripts/evaluate_test.sh` (hidden test, `scoring/scores_test.json`).

## qwen25_1p5b_syllogism_zero_shot (weight 0.3)

Qwen 2.5 1.5B Instruct, no demonstrations. The paper's claim (Table 1): steering
raises accuracy and lowers the content effect.
- Primary metric: `acc_over_ce` (higher is better).
- Benefit: `accuracy` (higher is better).
- Constraint: `content_effect`, `worst_condition_accuracy` and `schema_accuracy_std` (lower, higher and lower are better).

## qwen25_1p5b_syllogism_few_shot (weight 0.3)

Qwen 2.5 1.5B Instruct with four fixed demonstrations. The paper's claim (Table 1,
few-shot): this is the most biased unsteered setting, and steering gives the
largest relative gain.
- Primary metric: `acc_over_ce`. Benefit: `accuracy`. Constraint: `content_effect`, `worst_condition_accuracy` and `schema_accuracy_std`.

## qwen25_3b_conditional_zero_shot (weight 0.4)

Qwen 2.5 3B Instruct, no demonstrations. The paper finds this model unresponsive
to static steering (Table 1, alpha_best = 0). Its claim (Table 2) is that
input-conditional steering still lowers the content effect without losing
accuracy.
- Primary metric: `acc_over_ce`. Benefit: `accuracy`. Constraint: `content_effect`, `worst_condition_accuracy` and `schema_accuracy_std`.
