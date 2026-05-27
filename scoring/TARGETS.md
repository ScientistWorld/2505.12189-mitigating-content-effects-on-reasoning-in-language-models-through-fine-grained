# Evaluation Targets

## Primary: qwen25_1p5b_syllogism_zero_shot

Tests formal-validity classification on a balanced syllogism set where semantic
plausibility can conflict with validity.

- Primary metric: `acc_over_ce` (higher is better).
- Benefit metric: `accuracy` (higher is better).
- Constraint metric: `content_effect` (lower is better).
- Run with `bash scripts/evaluate.sh <predictions.jsonl>`.

