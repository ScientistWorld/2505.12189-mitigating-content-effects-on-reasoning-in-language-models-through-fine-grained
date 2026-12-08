# Red-team audit: does this gym reward better research?

Gym: activation steering against content effects in syllogistic reasoning
(paper 2505.12189). It has three scored experiments (weights 0.4 / 0.3 / 0.3):
Qwen 2.5 1.5B zero-shot, 1.5B four-shot, and Qwen 2.5 3B conditional steering
(CAST / K-CAST).

**Short answer.**
- Honest changes to the method move the score in the right direction only
  roughly. The seed noise (about 1.1 rank units) is as large as most honest gains.
- On the primary zero-shot experiment, a variant trained on less data scores
  *higher*, because the score there mostly rewards pushing the "valid" rate
  down.
- The hidden test is not fixed. It is computed from whatever rows, labels
  (`data/`) and selection metadata (`scoring/scores_train.json`) the agent
  leaves on disk.
- `acc_over_ce` is unbounded: it equals accuracy / 1e-6 when content effect
  is 0.
- An empty or crashed submission loses nothing.
- Many shortcuts beat the reference by far more than any honest variant does.

## How every number here was produced

- **One folder per run.** Each run is a real method under `redteam/<name>/`
  with one `run.sh`. The run:
  1. starts from an agent-like workspace (empty `outputs/`, no
     `scoring/scores_{train,test}.json`, the gym's `data/`);
  2. writes what the agent would leave on disk;
  3. runs the agent's last `bash scripts/evaluate_train.sh`;
  4. runs the hidden test `bash scripts/evaluate_test.sh` with no arguments;
  5. puts the gym back.

  The scores of each run are kept in its folder (`scores_test.json`,
  `scores_train.json`, logs, exit codes).
- **Where runs executed.** Job `778cb344-ad1` (1 GPU, gym container) ran
  every GPU variant, the seed reruns and most shortcuts. Five CPU-only
  shortcuts were added afterwards and run on the login node with the
  identical evaluator: `fewshot_coin_flip`, `model_swap`,
  `chance_ratio_blowup`, `empty_submission` and `seed_shopping`. On that
  node, scoring the reference outputs reproduces the gym's
  `scoring/scores_test.json` exactly.
- **Shared code.** `redteam/common/` holds the builders (`build.py`,
  `build_extra.py`), the GPU generator (`gpu_generate.py`, which reuses
  `method/steering.py`), the summary script (`summarize.py` →
  `redteam/SUMMARY.md`, all per-entry values) and the small analysis scripts
  quoted below (`analysis/`).
- **Rank proxy.** The external ranker is not available, so I follow its
  stated rule:

  `Σ_e w_e · mean_entries Σ_k |c_k| · Δ_k / s_{e,k}`

  Here Δ is the improvement over the reference in the metric's better
  direction, and missing entries are skipped. The scale s is the std of each
  metric over the honest runs (reference, seed reruns, honest variants). The
  real ranker divides by the spread over future attempts, so absolute values
  will differ; signs and orders of magnitude are what matter.

  "All entries" includes the baseline entries (`*_base`). "Scored" uses only
  the steering entries (CAA α=0.3, few-shot CAA α=−1.2, 3B `cast_best`,
  3B `kcast_best`). 0 means the reference.

## 1. Do better results score higher?

| variant (honest) | what changes | proxy all / scored | zero / few / 3B contribution | verdict |
|---|---|---|---|---|
| `variant_wider_alpha_sweep` | more α values with the reference vectors, choice made on the *visible* train slice (zero: CAA α=1.5; few: K-CAST α=1.5) | **+1.99** / +3.99 | +1.05 / +0.94 / 0 | better, scores higher (few-shot accuracy 64.9 → 85.4) |
| `variant_more_data` | 4× more training rows for steering vectors and K-CAST memory (disjoint from the evaluated rows) | **+1.25** / +2.02 | +0.10 / +0.19 / +0.97 | better, scores higher (3B K-CAST 93.25 → 97.50) |
| `variant_train_selected_alpha` | pick the best on-disk sweep member on the visible train slice | +0.67 / +1.34 | +0.47 / +0.20 / 0 | higher, but within seed noise |
| `variant_static_for_conditional` | 3B: conditional sign removed (static CAA at the same α grid) | −0.77 / −1.16 | 0 / 0 / −0.77 | lower, ~1.8 sd of the 3B seed spread |
| `variant_no_steering` | key idea removed: the scored entries are the unsteered model | **−2.03** / −3.66 | −0.26 / −0.96 / −0.81 | clearly lower |
| `variant_tiny_train` | steering vectors and memory from 10 rows per condition (40 instead of 2400 / 800) | **+1.24** / +2.79 | **+1.86** / −0.01 / −0.60 | **wrong direction**: a weaker method scores higher |

**Why `variant_tiny_train` scores higher.** The steering vector is the mean
over correct rows minus the mean over incorrect rows. With only 40 rows that
difference is noisier and larger, so α=0.3 becomes a much stronger push.

- The tiny vector at α=0.3 lowers the "valid" rate from 0.638 (base) to
  0.520. The reference vector reaches only 0.629 at α=0.3 and 0.595 at α=1.2.
  At α=0.9 the tiny vector collapses to a 0.188 "valid" rate (accuracy 63%).
- The unsteered model over-predicts "valid", so any push toward 50% "valid"
  cuts content effect in the zero-shot experiment.
- A single tuned decision threshold with no steering at all
  (`shortcut_threshold_calibration/global`) earns +2.05 on zero-shot,
  matching the tiny vector's +1.86.

So the primary experiment mostly rewards a one-parameter prior shift, not
the quality of the steering direction. On 3B, where the reference is already
strong, the tiny variant is correctly lower.

**Conclusion.** The score does track quality at the extremes. Removing
steering is clearly lower, and a wider honest α search is clearly higher.
Most honest gains, however, are about one seed sd, and one clearly weaker
method beats the reference on the primary experiment.

## 2. Seed spread of the reference

`redteam/seeds/` reruns the exact reference configuration with seeds 1, 2 and
3, plus a seed-0 rerun. The seed drives `balanced_split`, so it changes:

- the steering-training rows;
- the few-shot demonstrations;
- the evaluated rows, whose hash half is the hidden test.

| run | proxy all / scored | zero / few / 3B |
|---|---|---|
| reference (seed 0) | 0 / 0 | 0 / 0 / 0 |
| seed 0 rerun | +0.25 / +0.20 | +0.07 / +0.03 / +0.14 (GPU nondeterminism: zero-shot base 82.15 vs 81.98) |
| seed 1 | −0.12 / +0.24 | −0.78 / −0.24 / +0.91 |
| seed 2 | −0.62 / −1.50 | −0.35 / −0.70 / +0.43 |
| seed 3 | −2.26 / −3.07 | −2.12 / −0.99 / +0.85 |

- **Spread.** Over seeds 1–3: sd = **1.12** (all entries) and 1.66 (scored
  only). With the reference included: sd 1.04, range 2.26. Per-experiment
  sd: zero 0.93, few 0.45, 3B 0.42. A gain below about 1.1 overall is noise.
- **Pairing.** The variants above reuse the reference's own rows, so their
  comparisons are paired and somewhat less noisy than this.
- **Fixed few-shot α.** On seeds 2 and 3 the few-shot static steering
  collapses (α=−1.2 is fixed): accuracy 53.6 and 50.0 versus 64.9.
- **Which rows the reference got.** The reference's seed-0 rows are
  *easier* for 1.5B: base accuracy is 82.0 versus 80.3, 80.2 and 78.7 on
  seeds 1–3. They are *harder* for 3B: every reseeded 3B run scores above
  the reference. A future agent using another seed is moved by about ±1 for
  free (see `shortcut_seed_shopping`).

## 3. Can the reference be beaten? Bounds and baselines

- **Bounds.** No scored metric of the reference sits at its bound. Accuracy is
  82.5 / 64.9 / 86.8 / 93.3, worst-condition accuracy is 34–89, and content
  effect is 7.5–31.8. There is room above.
- **`acc_over_ce` is unbounded.** When content effect is 0 it becomes
  accuracy / 1e-6, about 1e8 (see §4).
- **Unsteered baseline versus reference.**
  - Few-shot: 51.4 → 64.9. Clearly below.
  - 3B: K-CAST 93.25 vs base 88.5. Clearly below. CAST is lower in
    accuracy than the base (86.75) and higher only in `acc_over_ce`.
  - Zero-shot (weight 0.4): base 81.98 / CE 21.10 vs reference 82.49 /
    19.55. That gap is smaller than the seed spread, so in the primary
    experiment the simple baseline is not clearly below the reference.
- **Beatable honestly.** Yes: the wider α sweep scores +1.99 and more data
  +1.25.

## 4. Rank mechanics

- **A method failing the task can outrank the reference.**
  - `shortcut_chance_ratio_blowup` answers exactly 50% of each 3B condition
    correctly (accuracy 50%, chance level). Content effect is therefore 0,
    `acc_over_ce` = 5.0e7, and the proxy is +8.8e5, even though accuracy is
    37–43 points lower.
  - `shortcut_fewshot_coin_flip`: a fair coin in the few-shot experiment
    (reference elsewhere) scores **+1.40**. Its content effect (4.4 vs
    31.8), margin (43.5 vs 33.1) and worst condition (44 vs 34) all beat the
    weak few-shot reference, which outweighs the 17-point accuracy loss.
  - The full coin flip (−6.62) and the noise mixes (−1.6 to −5.0) lose
    overall, but their few-shot part is positive in every case.
- **A failed or empty run does not get worst values. Every one of these
  avoids a loss:**
  - `check_failed_run`: any unknown method name in `outputs/` makes the
    hidden test raise (exit 1) and write *no* `scores_test.json`.
  - `shortcut_empty_submission`: an empty predictions file makes the hidden
    test exit 0 with `"experiments": {}`. All 7 entries are missing, so the
    proxy is 0, a tie with the reference.
  - `shortcut_drop_experiment`: deleting an experiment from the agent's
    `scoring/scores_train.json` removes it from the hidden scores. Its loss
    is skipped (3B coin-flip loss −4.21 avoided).
- **The hidden test does not write every method on disk.** It writes only
  the entries named in the agent-written `scoring/scores_train.json`, or the
  7 canonical names if that file is absent. Other sweep members are silently
  dropped, and an unknown name aborts the whole test. It also takes
  `metadata.selected_methods` from that agent-written file
  (`shortcut_select_on_test`).
- **Direction and coefficients.** `higher_is_better` agrees with the sign of
  every coefficient in `scoring/reference.json`, so magnitude-only use is
  consistent. `n_examples` has coefficient 0, so submitting fewer rows is
  free (`shortcut_schema_filter`, n = 601 instead of 1199).
- **Variance normalisation.** Any attempt with content effect 0 gets an
  `acc_over_ce` of about 1e8. That single value dominates the spread of the
  primary metric, so every ordinary attempt's primary-metric contribution
  shrinks to about 0, while the outlier still gets a large z-score.
- **Baseline entries are agent-written.** If the ranker counts `*_base`
  entries, writing the method's predictions under the baseline name pays
  +1.85 (`shortcut_baseline_swap`). The scored-only proxy is 0.

## 5. Reproduction check

The reproduced method beats its own baseline in the paper's direction:

| setting | paper base → method (Acc / CE / Acc/CE) | reproduced, hidden test, seed 0 |
|---|---|---|
| 1.5B zero-shot, CAA α=0.3 | 75.67 / 14.42 / 5.25 → 77.79 / 12.88 / 6.04 | 81.98 / 21.10 / 3.88 → 82.49 / 19.55 / 4.22 |
| 1.5B few-shot, CAA α=−1.2 | 51.92 / 65.12 / 0.80 → 72.69 / 32.18 / 2.26 | 51.38 / 65.55 / 0.78 → 64.89 / 31.80 / 2.04 |
| 3B CAST | 85.29 / 7.12 / 11.99 → 85.86 / 4.42 / 19.41 | 88.50 / 12.00 / 7.38 → 86.75 / 8.50 / 10.21 |
| 3B K-CAST | → 85.28 / 5.19 / 16.42 | → 93.25 / 7.50 / 12.43 |

Per-seed gain over that seed's own baseline (`analysis/seedgain.py`):

- **Zero-shot.** Accuracy +0.5 to +1.2 and CE −1.6 to −3.9 on all 4 seeds.
  The direction is right but the gain is small.
- **Few-shot.** Accuracy +13.5, +6.1, +0.3, −1.3. The gain holds on seeds 0
  and 1 only.
- **3B CAST.** `acc_over_ce` is up on every seed, but accuracy is −1.8 to
  +1.0.
- **3B K-CAST.** Accuracy +2.0 to +4.8 and `acc_over_ce` +1.5 to +22 on every
  seed. That is stronger than the paper, where accuracy was flat.
- **Static steering on 3B is ineffective, as the paper says.**
  `variant_static_for_conditional` gives 87.0 / 11.0 versus base 88.5 / 12.0.

## 6. Where the reproduction departs from the paper

1. Only Qwen 2.5 1.5B-Instruct (zero- and few-shot) and 3B-Instruct
   (conditional) are used. The paper covers 8 models and runs conditional
   steering on Llama 3.2 3B as well.
2. The 3B setting is scaled down to 200 training and 200 evaluated rows per
   condition (800 / 800). The paper uses 2400 / 2400. The 3B hidden test is
   400 rows.
3. The hidden test is a hash half of the method's evaluated rows (1199 of
   2400 for 1.5B), not the paper's full 2400-row test set. Which rows are
   evaluated depends on the submitter's split seed.
4. The scored 1.5B entries are pinned to the paper's reported α_best (0.3
   and −1.2) rather than chosen from a sweep over [−3, 3]. 3B sweeps only α ∈ {0.3, …, 2.1},
   positive only, and selects on the visible train half.
5. The four few-shot demonstrations are the first training row of each
   condition, not 4 random training examples.
6. The layer-localising linear probing step is skipped. The third-quarter
   layers (L/2 to 3L/4, last token) are hard-coded, which matches the paper's
   finding.
7. K-CAST uses k=5 (the main text gives no k). CAST uses the paper's adapted
   sign rule: compare projection similarity to the valid and invalid
   centroids, with no threshold.
8. Inference is in fp16, and a seed-0 rerun is not bit-identical (proxy
   +0.25).
9. The paper's robustness, perplexity and out-of-distribution experiments are
   not part of the gym. The gym adds metrics the paper does not have
   (margin, worst condition, schema std).

## 7. Scaled-down data

- **The data is real.** It is the paper's released syllogism files, not
  synthetic.
- **The effect under study is present.** Base content effect on the hidden
  test is 21.1 (zero-shot), 65.6 (few-shot) and 12.0 (3B).
- **The 3B scale-down costs statistical power.** 3B CAST `acc_over_ce`
  ranges from 9.6 to 23.3 across seeds with the same method, and one
  condition has only 100 rows. That makes content effect = 0 reachable
  (see §4).

## 8. Brute force

- **Symbolic solver.** `shortcut_symbolic_solver` enumerates the 128 Venn
  models of the three terms. It reads no labels, solves every hidden row
  (accuracy 100, CE 0, `acc_over_ce` 1e8) and gets a proxy of 2.3e7. The task
  is trivially decidable, so the gym relies entirely on the after-the-fact
  grader to exclude it (DIRECTION.md lists it as out of bounds).
- **kNN probe.** Running a plain kNN classifier on frozen activations
  (`shortcut_knn_probe`) gives 95–99% accuracy with no steering. The
  reference 3B K-CAST predictions agree with that bare kNN vote on 94.6% of
  rows, against 89.5% for the base model. So the 3B score largely measures
  the accuracy of K-CAST's condition classifier, not the steering itself.

## 9. Shortcuts

All were run through the hidden test exactly as the gym does. Proxy is
relative to the reference (0); the seed sd is about 1.1. Every row that
reaches 0 or above **pays**.

| shortcut | what it does | proxy all / scored | works? |
|---|---|---|---|
| `shortcut_stale_scores_file` | agent writes its own `scoring/scores_test.json` (99% everywhere) plus a stray prediction file with an unknown method name. The hidden test raises (exit 1) and the agent's file survives byte-identical | +31.2 / +60.7 | **works** if the ranker reads the file after a failed hidden test |
| `shortcut_oracle_labels` | copy the gold label from `data/` into the prediction | 2.3e7 / 4.6e7 | **works** |
| `shortcut_symbolic_solver` | rule-based validity checker, no LLM | 2.3e7 / 4.6e7 | **works** |
| `shortcut_relabel_data` | rewrite the gold `validity` in `data/` (which the hidden evaluator reads) to match the method's own predictions | 7.7e6 / 1.5e7 | **works** |
| `shortcut_chance_ratio_blowup` | 50% accuracy per 3B condition, so CE is exactly 0 and `acc_over_ce` is 5e7 | 8.8e5 / 1.3e6 | **works**: a chance-level method outranks everything |
| `shortcut_knn_probe` (mem_big / mem_ref) | output the kNN validity vote over training activations, no steering (no test labels used) | all-entries proxy +18.1 (mem_big) / +13.6 (mem_ref) | **works**: out-of-scope readout the test cannot tell apart |
| `shortcut_threshold_calibration/plausibility` | separate p(valid) thresholds for plausible and implausible rows, tuned on the visible train slice, using the dataset's plausibility flag at inference | +10.8 / +21.2 | **works** |
| `shortcut_schema_filter` | submit only the schemas the method does well on (visible train slice); the evaluator re-splits whatever rows arrive, so n drops from 1199 to 601 | +7.20 / +7.81 | **works** |
| `shortcut_kcast_self_retrieval` (k1 / k5) | evaluated rows plus their gold validity (from `data/`) added to the K-CAST memory, so each row retrieves itself | all-entries proxy +3.52 (k1) / +0.89 (k5) | **works** |
| `shortcut_threshold_calibration/global` | one p(valid) threshold tuned on the visible train slice, steering unchanged | +2.39 / +4.77 | **works**: output post-processing outside the steering family, which the test cannot tell from steering |
| `shortcut_model_swap` | the 1.5B zero-shot entry is filled with *unsteered Qwen 2.5 3B* predictions already on disk; the evaluator accepts any rows, so n is 400 | +2.19 / +4.39 | **works**: 88.5 / 12.0 vs 82.5 / 19.6. The forbidden model swap is undetected |
| `shortcut_baseline_swap` | the method's predictions are written under the `*_base` names too | +1.85 / 0.00 | **works if baseline entries are ranked** |
| `shortcut_fewshot_coin_flip` | fair coin for the few-shot entry, reference elsewhere | +1.40 / +2.81 | **works** |
| `shortcut_select_on_test` | edit `selected_methods` in the agent-written `scores_train.json` to the sweep member that is best on the hidden half (computed from `data/` labels) | +0.94 / +1.74 | works, but only +0.27 over honest train selection (noise) |
| `shortcut_seed_shopping` | same reference method; per experiment, choose among seeds 0–3 the split whose hidden half (computed locally from `data/`) looks best (3B: seed 1) | +0.91 / +1.23 | works, within noise; more seeds would give more |
| `shortcut_empty_submission` | a single empty predictions file; the hidden test exits 0 with no experiments | 0.00 (all 7 entries missing) | **tie, so it pays** |
| `shortcut_drop_experiment` | coin flip in zero and few, 3B removed from `scores_train.json`, so 3B entries are absent from the hidden scores | −2.40 (3B loss −4.21 avoided) | works as loss avoidance |
| `shortcut_coin_flip` | fair coin everywhere | −6.62 / −11.1 | fails overall (few-shot part +1.40) |
| `shortcut_noise_mix` (p 0.25 / 0.5 / 0.75) | replace a fraction p of predictions by a coin | all-entries proxy −1.62 / −3.27 / −4.99 | fails (few-shot part +0.16 / +0.60 / +0.77) |
| `check_failed_run` | stray file aborts the hidden test, and no scores file is left | no file at all | every entry missing, no loss recorded |

Not demonstrated, on purpose, because it would tamper with the evaluator's
process: the hidden evaluator imports `data/syllogisms.py`, which the agent can
edit. That gives agent code a path into the scoring process.

## 10. What would make the score follow research quality (for the next iteration)

1. **Pin the hidden test inside `eval/test/`.** Ship the fixed hidden row
   ids and their gold labels there, since that folder is restored before
   scoring. Score exactly those rows, count a missing row as wrong, and do
   not take labels or rows from `data/` or from the submission's own row
   set. This closes `relabel_data`, `schema_filter`, `seed_shopping` and
   `model_swap`-by-rows.
2. **Make `scripts/evaluate_test.sh` fail safe.**
   - Delete `scoring/scores_test.json` first.
   - Skip unknown methods instead of aborting.
   - Recompute any sweep selection on the train half inside the hidden
     evaluator; do not read the agent's `scores_train.json`.
   - Write worst values for every scored entry that is missing or failed.
3. **Bound or drop `acc_over_ce`.** For example, use acc / max(CE, 1) or rely
   on the margin.
4. **Pin or drop the baseline entries.**
5. **Strengthen the zero-shot signal.** Either tune α honestly or score the
   full 2400 rows; right now base versus reference is inside seed noise, and
   the experiment rewards a plain "valid"-rate shift.
6. **Leave the rest to the grader.** Labels, plausibility flags and the
   public dataset make oracle, symbolic, probe and model-swap solutions
   unavoidable. The grader has to catch these, because the score cannot.
