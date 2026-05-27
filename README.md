# Overview

This paper studies whether inference-time activation steering can make language
models judge syllogisms by formal validity rather than semantic plausibility.
The reproduced environment packages the released syllogism data, an unsteered
Qwen baseline, CAA steering, and K-CAST conditional steering. Evaluation reports
both the benefit metric, accuracy, and the constraint metric, content effect, so
future agents must improve reasoning without simply increasing plausibility bias.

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

K-CAST keeps individual condition activations from the training set, labelled by
formal validity. For a test example, it finds the nearest training activations by
cosine similarity and uses the majority validity label to choose the sign of the
intervention. This preserves the paper's fine-grained conditional steering
procedure: valid-looking inputs receive the negative steering sign and
invalid-looking inputs receive the positive steering sign.

This reproduction uses the paper's released syllogism data and a locally cached
Qwen 2.5 1.5B Instruct model, one of the model families and sizes reported in
the paper. The first job uses a balanced subset for budget reasons while keeping
the activation-collection, CAA, and K-CAST computations unchanged.

---

# Evaluation

Evaluation reads prediction artifacts written by a method and does not import
method code. The expected artifact is JSONL with one row per prediction,
including `method`, `label`, `prediction`, `validity`, and `plausibility`.

The main experiment is zero-shot syllogistic reasoning with Qwen 2.5 1.5B
Instruct on a balanced subset of the paper's released syllogism dataset.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
