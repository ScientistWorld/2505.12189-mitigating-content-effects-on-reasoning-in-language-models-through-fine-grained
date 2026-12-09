# Experiment Overview

All experiments score a balanced set of syllogisms: plausible valid, plausible
invalid, implausible valid and implausible invalid. Decisions are taken at an
operating point fixed by the evaluator. Each experiment asks whether formal
accuracy goes up and plausibility dependence goes down together. Any loss of
accuracy beyond a small fixed tolerance from the unmodified model counts as
failure.

## qwen25_1p5b_syllogism_zero_shot

Can a small model, asked directly, judge validity without leaning on whether the
conclusion sounds true? The unmodified model is fairly accurate but clearly
biased by content. This experiment establishes that the bias can be reduced
while accuracy is kept or improved.

## qwen25_1p5b_syllogism_few_shot

The same model and question, with four solved examples in the prompt. Here the
unmodified model is the most content-biased of the three settings. This
experiment establishes that the bias can be reduced in the presence of in-context
examples as well.

## qwen25_3b_conditional_zero_shot

A larger model that the paper finds unresponsive to a uniform, input-independent
intervention. This experiment establishes whether content bias can still be
reduced on such a model without loss of accuracy. It carries the largest weight
because it tests the paper's main new claim.
