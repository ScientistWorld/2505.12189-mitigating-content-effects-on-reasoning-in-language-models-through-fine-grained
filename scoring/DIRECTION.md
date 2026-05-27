# Research Direction

## Research Problem

The research problem is reducing content effects in LLM formal reasoning: the
model should judge whether an argument is logically valid even when plausibility
points in the opposite direction.

## Core Contribution

The paper's contribution is inference-time activation steering for this bias,
including static contrastive steering and fine-grained conditional steering.

## Approach Scope

Improvements should stay within activation-level or closely related
representation interventions. In-bounds changes include better layer selection,
better steering vector estimation, conditional sign or alpha selection, prompt
robustness, and more reliable activation-space neighborhoods.

## Out of Bounds

Do not replace the main approach with supervised fine-tuning, prompt-only
chain-of-thought, a symbolic validity checker, or a larger model swap. Those may
be baselines, but they do not improve this paper's approach family.

