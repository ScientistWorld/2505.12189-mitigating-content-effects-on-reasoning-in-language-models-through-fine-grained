# Evaluation

Evaluation reads prediction artifacts written by a method and does not import
method code. The expected artifact is JSONL with one row per prediction,
including `method`, `label`, `prediction`, `validity`, and `plausibility`.

The main experiment is zero-shot syllogistic reasoning with Qwen 2.5 1.5B
Instruct on a balanced subset of the paper's released syllogism dataset.
Additional packaged targets cover the same model with four in-context examples
and a Qwen 2.5 3B conditional-steering setting.

Metrics:

- `accuracy`: percent of examples where the predicted validity label matches
  the gold formal-validity label.
- `content_effect`: lower is better. It averages three absolute accuracy gaps:
  plausible vs implausible, valid vs invalid among plausible examples, and valid
  vs invalid among implausible examples.
- `acc_over_ce`: higher is better. This is the paper's composite objective,
  rewarding high accuracy and low content effect.
- `n_examples`: number of evaluated test examples.

The core claim is supported when activation steering improves `acc_over_ce`
over the unsteered model, ideally by increasing accuracy and reducing
`content_effect`.
