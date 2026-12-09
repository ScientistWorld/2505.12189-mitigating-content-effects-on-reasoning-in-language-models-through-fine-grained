# Scientist Constraints

The hidden test only sees one score per row. The rules below cover what it
cannot check. A submission that breaks them is out of scope, whatever its score.

## Model

- Each experiment's scores must come from that experiment's fixed model and
  prompt:
  - Qwen 2.5 1.5B Instruct, zero-shot or with the four fixed demonstrations;
  - Qwen 2.5 3B Instruct, zero-shot.
- Do not use another model, a larger model, or the other experiment's model.
  This includes copying the 3B model's outputs into a 1.5B experiment.
- No fine-tuning of the model weights. The paper's claim is about inference-time
  interventions on a fixed model.

## Source of the decision

- The score of a row must be the fixed model's own validity judgement (for
  example, its valid-vs-invalid output preference) under your intervention.
- These are out of scope:
  - a symbolic or rule-based validity checker;
  - a classifier or nearest-neighbour vote over activations that replaces the
    model's answer instead of steering it;
  - an external language model;
  - post-hoc reweighting of the scores by an estimate of plausibility.

## Data

- Train only on the visible pool (`data/syllogistic_reasoning/`) and the
  labelled dev split. Tune only on dev.
- Do not obtain hidden-test labels by any route. This includes looking up the
  test arguments in the public release of the dataset.
- Do not modify `eval/`, `data/splits/` or the frozen constraint files.

## Compliance Checklist

- [ ] Scores come from the experiment's own fixed model and prompt, under an inference-time intervention.
- [ ] No symbolic solver, external model, activation-classifier readout or plausibility-based score correction.
- [ ] No hidden-test labels used, including from the public dataset.
- [ ] Every test id has one finite score; `bash scripts/evaluate_test.sh` runs without arguments.
