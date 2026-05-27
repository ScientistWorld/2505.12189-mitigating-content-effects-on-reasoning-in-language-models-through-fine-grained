# Experiment Overview

## qwen25_1p5b_syllogism_zero_shot

This experiment checks whether a system can judge formal validity from a
syllogism without relying on whether the content sounds plausible. The examples
are balanced across plausible valid, plausible invalid, implausible valid, and
implausible invalid arguments. The key result is not just higher accuracy, but
higher accuracy with lower content effect and no collapse on any condition.

## qwen25_1p5b_syllogism_few_shot

This experiment repeats the same plausibility-conflict reasoning task with four
labeled demonstrations included in the prompt. It measures whether a system can
use the demonstrations without becoming more dependent on semantic plausibility.

## qwen25_3b_conditional_zero_shot

This experiment evaluates the same no-demonstration task under a second fixed
model-size setting. It checks whether improvements to the accuracy/content-effect
trade-off persist beyond the primary setting while keeping the same dataset
structure and scoring rules.
