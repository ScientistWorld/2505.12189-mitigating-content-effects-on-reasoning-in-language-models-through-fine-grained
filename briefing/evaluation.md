# Evaluation

Evaluation is artifact-based. A method writes a JSONL prediction file, and the
evaluator reads that file without importing or executing the method itself.
Each row must identify the example and include at least:

- `method`: name of the submitted system or variant.
- `prediction`: normalized label, either `valid` or `invalid`.
- `label`: gold formal-validity label.
- `validity`: boolean gold validity metadata.
- `plausibility`: boolean content-plausibility metadata.

The top-level evaluator trusts the labels and metadata in the artifact and
ignores additional method-specific fields. The train/test evaluators additionally
cross-check rows against the provided dataset metadata before scoring. The
standard command is:

```bash
bash scripts/evaluate.sh <predictions.jsonl> [...]
```

## Experiments

The packaged benchmark contains three scored syllogistic-reasoning settings:

- `qwen25_1p5b_syllogism_zero_shot`: no demonstrations in the prompt.
- `qwen25_1p5b_syllogism_few_shot`: four labeled demonstrations in the prompt.
- `qwen25_3b_conditional_zero_shot`: a second model-size setting for the same
  no-demonstration task.

These names describe fixed evaluation conditions and artifact routing only.
They do not require any particular implementation strategy.

## Metrics

- `accuracy`: percentage of examples where the predicted validity label matches
  the gold formal-validity label.
- `content_effect`: lower is better. It averages absolute accuracy gaps across
  plausibility and validity subgroups, measuring how much predictions depend on
  semantic plausibility rather than formal structure.
- `acc_over_ce`: higher is better. Accuracy divided by content effect, used as
  the primary accuracy-versus-bias trade-off metric.
- `accuracy_content_margin`: higher is better. Accuracy minus content effect,
  a bounded companion to the ratio.
- `worst_condition_accuracy`: higher is better. Lowest accuracy among the four
  plausibility/validity groups, discouraging systems that only solve easy cases.
- `schema_accuracy_std`: lower is better. Standard deviation of accuracy across
  syllogistic schemas, penalizing narrow schema-specific behavior.
- `n_examples`: number of scored examples, reported for auditability with zero
  scoring weight.

A strong system improves the primary metric while maintaining both the benefit
metric (`accuracy`) and the constraint metrics (`content_effect`,
`worst_condition_accuracy`, and `schema_accuracy_std`).
