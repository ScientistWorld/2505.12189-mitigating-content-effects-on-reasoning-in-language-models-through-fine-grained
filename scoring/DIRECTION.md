# Research Direction

## Research Problem

Reduce content effects in LLM formal reasoning. A fixed model should judge
whether a syllogism is logically valid even when plausibility points the other
way, and it should lose no accuracy doing so.

## Core Contribution

The paper's contribution is inference-time interventions on the model's
internal activations. These are a static form and a fine-grained,
input-conditional form, and the latter also works on models that do not respond
to the static one.

## Approach Scope

In bounds: interventions on the fixed model's activations at inference time and
how they are estimated and applied. Examples:
- where and how to intervene;
- how the intervention is estimated from the visible pool;
- how its strength or direction is set per input;
- how robustly it transfers across prompts and models.

All of this is trained on the visible pool and tuned on dev.

## Out of Bounds

Replacing the fixed model's own judgement. See `scoring/CONSTRAINTS.md`:
- symbolic validity checkers;
- activation classifiers used as the answer;
- other or larger models;
- fine-tuning;
- plausibility-based score corrections;
- any use of hidden-test labels.
