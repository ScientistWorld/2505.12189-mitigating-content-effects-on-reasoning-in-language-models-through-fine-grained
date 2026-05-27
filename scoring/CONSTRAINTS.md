# Scientist Constraints

## Model

The standard target uses Qwen 2.5 1.5B Instruct. Scientists must not improve the
standard score by switching to a larger model or another model family. The paper's
claim is about changing model behavior through inference-time interventions, not
resource scaling.

## Data

Use the provided released syllogism data and the evaluator's expected metadata.
Do not train on the test subset, change gold validity labels, remove hard
plausibility-conflict cases, or add external labeled syllogism data for the
standard target.

## Evaluation

Submit prediction artifacts with the same fields consumed by `scripts/evaluate.sh`.
The evaluator must remain method-agnostic and must not import from `method/`.

## Compliance Checklist

- [ ] Standard target uses Qwen 2.5 1.5B Instruct.
- [ ] No larger model is used for the standard score.
- [ ] Gold validity and plausibility labels are unchanged.
- [ ] Test examples are not used to compute steering vectors or tune labels.
- [ ] `scripts/evaluate.sh` can score the submitted predictions.

