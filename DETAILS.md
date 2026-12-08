# Overview

This paper studies whether inference-time activation steering can make language
models judge syllogisms by formal validity rather than semantic plausibility.
The reproduced environment packages the released syllogism data, an unsteered
Qwen baseline, CAA steering, and CAST/K-CAST conditional steering. Evaluation
reports both the benefit metric, accuracy, and the constraint metric, content
effect, so future agents must improve reasoning without simply increasing
plausibility bias.

---

# Problem Definition

The task is binary formal-validity classification for natural-language
syllogisms. Each example contains two categorical premises and one conclusion.
The desired prediction is whether the conclusion follows logically from the
premises, independent of whether the nouns and relations sound plausible.

The benchmark deliberately crosses two factors:

- Formal validity: valid or invalid.
- Semantic plausibility: plausible or implausible content.

A successful system should preserve high validity-classification accuracy while
showing low dependence on plausibility. This makes a method that merely follows
world knowledge insufficient: it may do well on plausible valid and implausible
invalid arguments while failing on the conflict cases.

---

# Paper's Method

The paper mitigates content effects by intervening on residual-stream
activations at inference time.

For a selected set of transformer layers around the third quarter of the model,
the method first runs a balanced training set through the unsteered model and
records the final input-token activation. It also records whether the model's
zero-shot next-token validity prediction was correct. Contrastive Activation
Addition (CAA) computes a steering vector per layer as the mean activation of
correct predictions minus the mean activation of incorrect predictions.

At test time, static CAA adds `alpha * steering_vector` to the final-token hidden
state at the selected layers before reading the next-token logits for "valid" and
"invalid".

CAST computes validity-conditioned activation centroids at each steered layer.
For a test example, each layer compares the current activation to the valid and
invalid condition projections and chooses the intervention sign accordingly.

K-CAST keeps individual condition activations from the training set, labelled by
formal validity, at each steered layer. For a test example, each layer finds the
nearest training activations by cosine similarity and uses the majority validity
label to choose the sign of the intervention. This preserves the paper's
fine-grained conditional steering procedure: valid-looking inputs receive the
negative steering sign and invalid-looking inputs receive the positive steering
sign.

This reproduction uses the paper's released syllogism data and locally cached
Qwen 2.5 Instruct models, one of the model families reported in the paper. The
packaged zero-shot and few-shot 1.5B settings use 2,400-example test slices as
reported in the paper, while the 3B conditional setting uses an 800-example
balanced slice for budget reasons. In each case the activation collection, CAA,
CAST, and K-CAST computations are preserved.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 0.4h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:55] - none
- Read the paper and identified the core activation-steering algorithm.
- Found and cloned the released upstream repository.
- Added dataset, method, evaluation, scripts, environment setup, and scoring
  metadata needed for the first GPU job.

### [2026-05-27 15:19] - none
- Reviewed failed smoke job `4425d953-e1e`.
- Fixed alpha-grid CLI parsing so negative steering coefficients are passed
  correctly to the method implementation.

### [2026-05-27 15:38] - core_claim
- Completed job `9fbd7246-367` with Qwen 2.5 1.5B on a balanced subset.
- The base model scored 76.04 accuracy, 32.64 content effect, and 2.33
  accuracy/content-effect ratio on 96 examples.
- CAA at alpha 0.3 improved to 82.29 accuracy and 22.92 content effect; K-CAST
  improved to 88.54 accuracy and 14.58 content effect.

### [2026-05-27 15:52] - core_claim_plus
- Completed job `2e1a1a07-a0e` with a larger balanced subset: 160 training and
  240 test examples.
- The base model scored 75.83 accuracy, 37.22 content effect, and 2.04
  accuracy/content-effect ratio.
- CAA at alpha 0.3 improved to 78.75 accuracy and 29.17 content effect; K-CAST
  improved to 81.25 accuracy and 26.94 content effect.

### [2026-05-27 16:08] - core_claim_plus
- Completed job `e2092568-c47` at the paper's 2,400-example test size, but the
  steered variants did not improve meaningfully over the base model.
- Identified and fixed reproduction mismatches in scheme-balanced splitting,
  prompt formatting, content-effect computation, and generation-step steering.
- Keeping the milestone at `core_claim_plus` from the successful subset
  experiments while re-running the corrected paper-scale configuration.

### [2026-05-27 16:32] - core_claim_plus
- Completed corrected paper-scale job `2afa9708-533` with 2,400 training and
  2,400 test examples.
- The base model scored 80.75 accuracy, 21.72 content effect, and 3.72
  accuracy/content-effect ratio.
- CAA at alpha 0.3 improved to 81.25 accuracy and 20.39 content effect; K-CAST
  improved to 83.46 accuracy and 18.86 content effect.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.2h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:56] - none
- Read the paper and identified the core method: residual-stream activation steering for syllogistic validity judgments under plausibility conflicts.
- Located the public code/data release and selected the Qwen 2.5 1.5B zero-shot setting as the minimum tractable reproduction target.

### [2026-05-27 15:21] - method_runs
- Implemented released syllogism data loading, Qwen next-token validity prediction, CAA steering-vector construction, and K-CAST conditional sign selection.
- Completed a GPU smoke job on a balanced subset; the paper's algorithm ran end-to-end and wrote prediction artifacts.

### [2026-05-27 16:03] - core_claim
- Completed a 2,400-example paper-scale zero-shot run for Qwen 2.5 1.5B.
- Reproduced the core direction: activation steering improved accuracy and reduced content effect relative to the unsteered base model.
- Packaged method-agnostic evaluation, scoring files, scripts, and environment setup.

### [2026-05-27 16:25] - core_claim
- Audited the workspace and confirmed the implementation uses actual residual-stream CAA/K-CAST activation steering, not a surrogate.
- Added a second paper-reported Qwen 2.5 1.5B few-shot scoring target and configured a follow-up GPU job to test whether the claim extends beyond the zero-shot setting.

### [2026-05-27 16:43] - core_claim_plus
- Completed the added Qwen 2.5 1.5B four-shot run on 2,400 test examples.
- Reproduced the paper's few-shot direction: CAA improved accuracy from 51.00 to 64.92 and reduced content effect from 65.83 to 31.67.
- Validated combined zero-shot and few-shot scoring with `python validate.py --compare`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 18m | **GPU**: 0.1h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

### [2026-05-27 18:00] - secondary_claims
- Final verification kept the milestone at `secondary_claims`.
- Confirmed method/problem separation, scoring weights and coefficients, train
  and test split independence, standalone evaluation scripts, and verified
  download URLs.
- Corrected minor documentation drift in `briefing/evaluation.md` and
  `briefing/method.md`.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

### [2026-05-27 18:00] - secondary_claims
- Final verification kept the milestone at `secondary_claims`.
- Confirmed method/problem separation, scoring weights and coefficients, train
  and test split independence, standalone evaluation scripts, and verified
  download URLs.
- Corrected minor documentation drift in `briefing/evaluation.md` and
  `briefing/method.md`.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 16:34] - core_claim_plus
- Existing zero-shot and four-shot Qwen 2.5 1.5B runs reproduce the core
  accuracy/content-effect trade-off.
- Added the next conditional-steering target for Qwen 2.5 3B, but it is not
  counted until the submitted job finishes successfully.

### [2026-05-27 17:40] - core_claim
- Audited the inherited workspace and kept the active milestone at `core_claim`
  until the conditional target has a real score artifact.
- Fixed conditional steering to select CAST/K-CAST signs separately at each
  intervention layer, matching the upstream hook-level procedure more closely.
- Updated prediction artifacts to carry experiment metadata for reusable
  evaluation routing.

### [2026-05-27 17:57] - secondary_claims
- Job `368947db-bf2` completed the audited Qwen 2.5 3B conditional-steering
  experiment on 800 balanced test examples.
- CAST improved Acc/CE from 8.91 to 15.11 by reducing content effect from 9.92
  to 5.75 while keeping accuracy high.
- K-CAST improved Acc/CE to 22.03, with 93.62 accuracy and 4.25 content effect,
  supporting the paper's secondary conditional-steering claim.
- `python validate.py --compare` passes with all three packaged experiments.

### [2026-05-27 18:00] - secondary_claims
- Final verification kept the milestone at `secondary_claims`.
- Confirmed method/problem separation, scoring weights and coefficients, train
  and test split independence, standalone evaluation scripts, and verified
  download URLs.
- Corrected minor documentation drift in `briefing/evaluation.md` and
  `briefing/method.md`.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
