# Experiment Overview

## qwen25_1p5b_syllogism_zero_shot

This experiment checks whether a model can judge syllogistic validity while
resisting semantic plausibility bias. It compares an unmodified Qwen model with
intervened variants on a balanced mix of plausible valid, plausible invalid,
implausible valid, and implausible invalid arguments. The key result is not just
higher accuracy, but higher accuracy with lower content effect.

## qwen25_1p5b_syllogism_few_shot

This experiment tests the same plausibility-conflict reasoning task when the
model receives four labeled examples in the prompt. It checks whether the
intervention still improves the accuracy/content-effect trade-off when an
in-context learning signal is present.

## qwen25_3b_conditional_zero_shot

This experiment checks whether conditional interventions improve the
accuracy/content-effect trade-off on a model where one fixed intervention
strength is not enough. The comparison keeps the same balanced syllogism task
and scores whether conditional variants reduce plausibility sensitivity without
sacrificing formal-validity accuracy.
