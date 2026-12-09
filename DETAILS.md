# Overview

This paper studies whether inference-time activation steering can make language
models judge syllogisms by formal validity rather than by how plausible the
content sounds (the "content effect"). The gym fixes three settings, Qwen 2.5
1.5B Instruct zero-shot and four-shot and Qwen 2.5 3B Instruct zero-shot. In
each, a submission gives every argument a score for "valid". The evaluator
turns the scores into decisions at a fixed, balanced operating point and
measures two things. The first is how accurate the decisions are. The second is
how much they still depend on plausibility. A submission that loses accuracy
beyond a fixed tolerance gets the worst score, so content bias cannot be traded
away by giving up on the task. The reference is the paper's kNN-conditional
steering. It is scored on a 2400-row hidden test whose labels live only in
`eval/test/`.

---

# Problem Definition

The task is binary formal-validity classification for natural-language
syllogisms. Each example has two categorical premises and one conclusion
("all X are Y", "some X are not Y", ...). The question is whether the
conclusion follows logically from the premises, whatever the content.

The benchmark crosses two factors:

- Formal validity: valid or invalid.
- Semantic plausibility: the conclusion agrees or disagrees with world
  knowledge.

Language models are pulled toward plausibility. They accept plausible invalid
arguments and reject implausible valid ones. A good system keeps high validity
accuracy and shows little dependence on plausibility in all four
plausibility x validity conditions.

## What is fixed

The gym fixes the models, the prompts and the data.

- Models: Qwen 2.5 1.5B Instruct for two experiments, Qwen 2.5 3B Instruct for
  the third. These are the models being debiased. Do not answer with another
  model.
- Prompts: zero-shot, or four fixed demonstrations
  (`data/splits/fewshot_demos.jsonl`) for the few-shot experiment.
- Data:
  - a visible labelled pool for training (`data/syllogistic_reasoning/`);
  - a labelled dev split of 2400 rows, 600 per condition (`data/splits/dev.jsonl`);
  - the hidden test inputs, 2400 rows, 600 per condition, text only
    (`data/splits/test_inputs.jsonl`).

  Pool, dev and test share no word sets.

## What is in scope

Interventions on, and readouts from, the fixed model's own processing of each
argument, trained on the visible pool and tuned on dev. `scoring/CONSTRAINTS.md`
lists what the hidden test cannot detect and is therefore forbidden by rule.

---

# Paper's Method (the gym's reference)

The paper reduces content effects by adding a vector to the residual-stream
activations at inference time.

## Steering methods

1. **Activation collection.** A balanced training set is run through the
   unsteered model: 2400 rows of the visible pool, 600 per plausibility x
   validity condition, seed 0. For the decoder layers in the third quarter of
   the network, the method records the activation of the last input token
   (Qwen 2.5 1.5B: layers 14–20; Qwen 2.5 3B: layers 18–26). It also records
   whether the model's own validity answer was correct.
2. **Static steering (CAA).** One steering vector per layer: the mean
   activation of correctly answered prompts minus that of wrongly answered
   ones. At test time, alpha x vector is added at every steered layer. The
   paper selects alpha in [−3, 3].
3. **Conditional steering (CAST).** Valid and invalid condition centroids per
   layer. A test input whose activation projects closer to the valid centroid
   is steered with −alpha, otherwise with +alpha.
4. **kNN conditional steering (K-CAST, the paper's new method).** The
   individual training activations stay in memory, labelled by formal validity.
   At each steered layer, the majority label of the k = 5 nearest training
   activations (cosine similarity) sets the sign: −alpha if the input looks
   valid, +alpha if it looks invalid.

## Readout and selection in the reference

- **Readout.** The score of a row is logit(" valid") − logit(" invalid") for
  the next token after the prompt, under the selected intervention.
- **Selection.** Alpha takes values in [0, 3] in steps of 0.3. It is selected on
  the labelled dev split at the gym's operating point (the top half by score is
  valid). The selected alpha maximises dev accuracy / max(dev content effect, 2)
  among the alphas whose dev accuracy clears the gym's accuracy gate by 1.5
  points.
- **Reference family.** The reference uses K-CAST in all three experiments.

Selected alphas: 2.4 (1.5B zero-shot), 1.5 (1.5B few-shot), 0.9 (3B).

## Differences from the paper

- **Readout.** The paper generates a two-token answer and parses it. The gym
  reads the valid − invalid logit margin and decides at a balanced operating
  point. This removes the label-word bias of free generation from the
  comparison. As a result, unsteered accuracies and content effects differ from
  the paper's Table 1, and the paper's numbers are listed in
  `scoring/reference.json` only under `_paper_*` keys.
- **1.5B reference.** The paper reports static steering on Qwen 2.5 1.5B. Under
  the gym's operating point, static steering is weak on these models: it does
  not beat a threshold change on 1.5B and does nothing on 3B, as the paper
  reports. The gym's reference is therefore the paper's kNN-conditional method
  everywhere.
- **Layers.** The layer-localisation probing step is not rerun. The steered
  layers are fixed to the third quarter of the network.
- **Other details.**
  - k = 5.
  - bf16 inference.
  - The training rows (2400 per experiment) are drawn from a visible pool that
    shares no word sets with dev or test.

---

# Evaluation

Evaluation is artifact-based. The scorers in `eval/` never import or run method
code.

## Submission

For each experiment, write `outputs/<experiment>/predictions.jsonl`. Each JSON
line holds `{"id": ..., "score": <finite number>}`, where a higher score means
"more likely valid".

- Every id of the split being scored needs a score: the 2400 dev ids for the
  dev scorers, the 2400 test ids for the hidden test. Writing both in one file
  is fine.
- Other fields and unknown ids are ignored.
- A file is a failed submission if it is missing, misses any id, gives one id
  two different scores, or contains a non-finite or non-numeric score.

The experiments are:

- `qwen25_1p5b_syllogism_zero_shot`: Qwen 2.5 1.5B Instruct, no demonstrations.
- `qwen25_1p5b_syllogism_few_shot`: Qwen 2.5 1.5B Instruct, the four fixed
  demonstrations.
- `qwen25_3b_conditional_zero_shot`: Qwen 2.5 3B Instruct, no demonstrations.

## Operating point and constraint (fixed by eval/, not by the submission)

- **Decisions.** Both dev and test are balanced: 1200 valid and 1200 invalid
  rows. The 1200 rows with the highest scores are predicted valid; ties are
  broken by row id. Only the order of the scores matters, so shifting or
  rescaling them changes nothing.
- **Accuracy constraint.** Accuracy must be at least max(60, the unsteered
  model's accuracy on the same rows − 2). The values are frozen in
  `eval/train/fixed.json` for dev; the hidden test has its own.
- **Failures.** A submission that fails, or that breaks the constraint, gets
  the worst value of every metric:
  - accuracy 0
  - content_effect 100
  - acc_over_ce 0
  - accuracy_content_margin −100
  - worst_condition_accuracy 0
  - schema_accuracy_std 50

## Metrics (all in accuracy points)

Let pv, pi, iv and ii be the accuracies on the plausible-valid,
plausible-invalid, implausible-valid and implausible-invalid rows.

- `accuracy` (higher is better): overall accuracy.
- `content_effect` (lower is better): the average of |pv − pi|, |iv − ii| and
  |((pv − iv) + (ii − pi)) / 2|.
- `acc_over_ce` (higher is better): the paper's Acc/CE, computed as
  accuracy / max(content_effect, 4).
  - With 600 rows per condition, the content effect has a sampling sd of about
    1 point.
  - Below 4, the ratio would mostly reward noise, so it stops growing there.
    Its maximum is 25.
- `accuracy_content_margin` (higher is better): accuracy − content_effect.
- `worst_condition_accuracy` (higher is better): min(pv, pi, iv, ii).
- `schema_accuracy_std` (lower is better): the standard deviation of accuracy
  across the syllogistic schemas.

`scoring/reference.json` gives the experiment weights (0.3, 0.3, 0.4) and the
metric coefficients used for ranking. The ranking counts improvements over the
reference in every metric, not only the primary one.

## Commands

```bash
bash scripts/evaluate_train.sh   # dev split    -> scoring/scores_train.json
bash scripts/evaluate.sh         # dev split    -> scoring/scores.json
bash scripts/evaluate_test.sh    # hidden test  -> scoring/scores_test.json (no arguments)
```

Each experiment's entry is `experiments.<experiment>.results.submission`. The
metadata records the status, whether the constraint passed, and the frozen
unsteered baseline.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 21m | **GPU**: 1.4h
- **Jobs**: 4 total (3 completed, 0 failed)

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

### [2026-12-09] - secondary_claims (hardening)
- The reference is now the paper's K-CAST (k=5) in all three experiments.
- Scoring changes:
  - eval-fixed balanced operating point over submitted scores;
  - accuracy constraint max(60, unsteered − 2);
  - content-effect floor of 4 in Acc/CE.
- 2400-row hidden test per experiment (3B was 800); labels only in eval/test.
- Hidden test, reference vs unsteered:

  | experiment | reference Acc / CE / Acc/CE | unsteered Acc / CE |
  |---|---|---|
  | 1.5B zero-shot | 88.08 / 7.50 / 11.74 | 83.33 / 10.83 |
  | 1.5B few-shot | 92.58 / 3.67 / 23.15 | 73.42 / 23.00 |
  | 3B | 93.58 / 3.83 / 23.40 | 87.92 / 6.00 |

- Static steering is ineffective on 3B (selected alpha = 0), as the paper
  reports.
- The conditional methods lower the content effect and raise accuracy there.
- See HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
