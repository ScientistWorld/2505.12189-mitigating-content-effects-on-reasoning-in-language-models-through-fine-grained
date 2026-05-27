# Evaluation Targets

## Primary: qwen25_1p5b_syllogism_zero_shot

Tests formal-validity classification on a balanced syllogism set where semantic
plausibility can conflict with validity.

- Primary metric: `acc_over_ce` (higher is better).
- Benefit metric: `accuracy` (higher is better).
- Constraint metric: `content_effect` (lower is better).
- Run with `bash scripts/evaluate.sh <predictions.jsonl>`.

## Additional: qwen25_1p5b_syllogism_few_shot

Repeats the same evaluation with the paper's four-example in-context prompting
condition for Qwen 2.5 1.5B Instruct.

- Primary metric: `acc_over_ce` (higher is better).
- Benefit metric: `accuracy` (higher is better).
- Constraint metric: `content_effect` (lower is better).
- Run with `bash scripts/evaluate.sh <zero-shot-predictions.jsonl> <few-shot-predictions.jsonl>`.

## Additional: qwen25_3b_conditional_zero_shot

Tests the conditional-steering claim on a larger Qwen model where the paper
reports static steering as ineffective.

- Primary metric: `acc_over_ce` (higher is better).
- Benefit metric: `accuracy` (higher is better).
- Constraint metric: `content_effect` (lower is better).
- Run with `bash scripts/evaluate.sh <conditional-predictions.jsonl>`.
