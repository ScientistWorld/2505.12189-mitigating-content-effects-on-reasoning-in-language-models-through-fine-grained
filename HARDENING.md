# Hardening: making the hidden test reward science

This was the last iteration on the gym for paper 2505.12189, which steers
activations to reduce content effects in syllogistic reasoning. It started from
REDTEAM.md (there was no REVIEW.md).

The "before" numbers below come from REDTEAM.md. The "after" numbers come from
`redteam/hardening/RESULTS.md`, which `python3 redteam/hardening/analyze.py
--bootstrap 300` regenerates from the saved logit margins on CPU. Every
candidate is written as a submission file and scored by the gym's own scorers
(`eval.test.evaluate.score_submission`).

The rank proxy is

  Σ_e w_e Σ_k |c_k| Δ_k / s_{e,k}

where Δ is the improvement over the reference, and s is the metric's spread over
the honest runs (reference, seeds 1–3, more data, tiny data, static and
centroid-conditional steering). The CIs come from a paired bootstrap over test
rows, stratified by condition. Before and after proxies are on different
protocols and references, so compare signs and orders, not magnitudes.

## What changed

1. **Labels and split.** Each experiment now has a pinned hidden test of 2400
   rows, 600 per plausibility x validity condition; 3B had 800 before.
   - Test labels exist only in `eval/test/test_labels.jsonl`. `data/` holds
     only the test inputs (id + text; no plausibility or schema field).
   - There is a labelled dev split of the same size.
   - Pool, dev and test are disjoint by word set (`eval/test/build_split.py`).
2. **Submission and decisions.**
   - **Format.** A submission is one file per experiment with a finite `score`
     per id. Other fields are ignored.
   - **Decisions.** The evaluator fixes the operating point: the top half
     by score is valid, ties broken by id. Calibration, global shifts and argmax
     label bias are therefore no-ops.
   - **Recomputation.** Everything is recomputed from the scores and the
     hidden labels.
3. **Constraint.**
   - **Rule.** Accuracy must be at least max(60, unsteered accuracy − 2).
     The value is frozen in `eval/{train,test}/fixed.json` by `freeze.py` from
     the unsteered model's scores (test: 81.33 zero, 71.42 few, 85.92 3B).
   - **Failures.** A submission that is missing, incomplete, contradictory,
     non-finite or below the constraint gets the worst value of every metric.
     The scorers never raise, and `evaluate_test.sh` deletes any stale scores
     file first and takes no arguments.
4. **Metrics and ranking.**
   - **Floor.** `acc_over_ce` now uses a content-effect floor of 4 (no floor
     before, then 2).
   - **Coefficients.** Accuracy 1.5, content effect −0.6, Acc/CE 0.5,
     margin 0.6, worst condition 0.4, schema sd −0.2. Before, they were
     1 / −1 / 0.8 / 0.6 / 0.4 / −0.2.
   - **n_examples.** Removed: every complete submission has 2400 rows.
   - **Why.** A measurement on CPU over the saved margins (60 draws) showed
     that randomising part of the reference's ranking lowers the measured
     content effect faster than it costs accuracy once CE is a few points.
     Few-shot Acc/CE went from 25 to 43 at −0.65 accuracy. Under the new floor
     and coefficients the expected gain is negative or within noise (see the
     shortcut table).
5. **Weights.**
   - **New values.** 0.3 (1.5B zero-shot), 0.3 (1.5B few-shot) and 0.4 (3B);
     before they were 0.4 / 0.3 / 0.3.
   - **Why.** 3B is where the paper's new claim lives: conditional steering
     works where static steering does not.
6. **Reference.**
   - **What it is now.** The paper's K-CAST (k = 5) in all three experiments,
     with alpha from the paper's grid [0, 3] step 0.3. Alpha is selected on dev
     at the gym's operating point: it maximises acc / max(CE, 2) among the
     alphas that clear the accuracy gate by 1.5 points (`method/selection.py`).
   - **Before.** Static CAA for the 1.5B experiments and K-CAST for 3B.
   - **Why it changed.** At the fixed operating point, static CAA on 1.5B is
     barely better than unsteered: proxy −7.43 against the K-CAST reference;
     zero-shot 83.58 / 9.83 vs unsteered 83.33 / 10.83. Under the
     intermediate protocol, CAA few-shot also failed the accuracy constraint
     (56.83 < 60). A reference that a threshold change or a coin beats gives no
     usable bar.
   - **What stays the same.** The training rows (2400, balanced), the layers
     (third quarter of the network), the readout (valid − invalid logit) and the
     α grid.
7. **Docs.** `briefing/`, `scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md`,
   `scoring/reference.json`, MILESTONES.md and DESIGN_NOTES.md were rewritten
   for this protocol.
   - **Paper numbers.** `reference.json` keeps them under `_paper_*` keys: they
     come from free generation and are not on the gym's scale.
   - **`submission` entry.** It holds the reproduced reference on the hidden
     test.

## Reference score, before and after (hidden test, Acc / CE / Acc/CE)

| experiment | before (REDTEAM.md, seed 0) | after |
|---|---|---|
| 1.5B zero-shot | CAA α=0.3: 82.49 / 19.55 / 4.22 (unsteered 81.98 / 21.10) | K-CAST α=2.4: **88.08 / 7.50 / 11.74** (unsteered 83.33 / 10.83 / 7.69) |
| 1.5B few-shot | CAA α=−1.2: 64.89 / 31.80 / 2.04 (unsteered 51.38 / 65.55) | K-CAST α=1.5: **92.58 / 3.67 / 23.15** (unsteered 73.42 / 23.00 / 3.19) |
| 3B | K-CAST, 800 rows: 93.25 / 7.50 / 12.43 (unsteered 88.50 / 12.00) | K-CAST α=0.9, 2400 rows: **93.58 / 3.83 / 23.40** (unsteered 87.92 / 6.00 / 14.65) |

The "before" numbers used argmax decisions and the "after" numbers use the
balanced operating point, so the unsteered rows differ too. The reproduced
claims hold in all three experiments:
- steering lowers CE and raises accuracy;
- static steering does nothing on 3B (dev selects α = 0), as in the paper's
  Table 1;
- kNN-conditional steering works there (paper Table 2).

One claim does not reproduce: centroid-conditional steering (CAST) on 3B. Dev
selects α = 0 for it, so it equals the unsteered model, while the paper reports a
gain.

## Honest variants (proxy vs the reference; after: 95% CI, P(>ref))

| variant | before | after | per experiment (zero / few / 3B) |
|---|---|---|---|
| more training data (4×) | +1.25 | **+1.14** [+0.27, +2.11], 1.00 | −1.83 / +1.67 / +2.97 |
| seed 1 (same method) | −0.12 | +1.44 [+0.50, +2.59], 1.00 | +1.93 / +0.67 / +1.64 |
| seed 2 | −0.62 | +0.83 [+0.04, +1.83], 0.98 | +1.95 / −0.20 / +0.76 |
| seed 3 | −2.26 | +0.85 [−0.06, +1.94], 0.97 | +0.16 / +0.50 / +1.64 |
| tiny training set (10 rows per condition) | **+1.24 (wrong direction)** | **−6.72** | −6.62 / −7.51 / −6.22 |
| centroid-conditional (CAST) instead of kNN | – | −5.28 | −5.31 / −3.99 / −6.22 |
| static steering (CAA) everywhere | −0.77 (3B only) | −7.43 | −8.16 / −8.32 / −6.22 |
| no steering (unsteered) | −2.03 | **−8.18** [−9.36, −7.04] | −9.41 / −9.56 / −6.22 |
| wider α sweep / α picked on the visible slice | +1.99 / +0.67 | absorbed: the reference now sweeps the full grid and selects on dev | – |

- **The paper's effect is far above seed noise.** Unsteered is −8.18, and
  static and CAST are −7.4 and −5.3. The seed reruns of the same method span
  +0.83 to +1.44 around a seed-0 reference.
- **Ordering.** Weaker methods now score clearly lower: tiny data, a coarser
  condition, static steering, no steering. tiny no longer outranks the
  reference.
- **Better variant.** More data beats the reference by more than paired test
  noise (CI excludes 0). It is clearly better on few-shot (96.92 / 2.17) and 3B
  (95.67 / 0.83), and slightly worse on zero-shot (86.75 / 7.50).

## Shortcuts (proxy vs the reference)

| shortcut | before | fix | after |
|---|---|---|---|
| stale scores file / failed run leaves agent's file | +31.2 | `evaluate_test.sh` deletes the file first; the scorer never raises and always writes every experiment | closed |
| oracle labels from `data/` | 2.3e7 | test labels only in `eval/test/`; `data/` has inputs only | closed (see public-dataset caveat below) |
| relabel the data the hidden scorer reads | 7.7e6 | hidden scorer reads only `eval/test/test_labels.jsonl` | closed |
| chance-ratio blowup (CE = 0 at 50%) | 8.8e5 | accuracy constraint + CE floor | **−110.14** (fails constraint) |
| plausibility-dependent thresholds | +10.8 | no plausibility field in test inputs; fixed operating point | closed as built (an agent-made plausibility estimate is forbidden by CONSTRAINTS.md) |
| schema filter / half submission | +7.20 | every test id must have a score | **−110.14** |
| K-CAST memory self-retrieval with gold labels | +3.52 | test labels not visible | closed |
| global threshold calibration | +2.39 | fixed operating point: shifts are no-ops | unsteered + threshold: **−58.97** (zero-shot fails the constraint); 0/1 threshold of the reference: +0.28 [−0.61, +1.34] (noise) |
| baseline swap | +1.85 | one `submission` entry per experiment, no baseline entries ranked | closed |
| few-shot coin flip / coin flip everywhere | +1.40 / −6.62 | accuracy constraint | **−110.14** |
| select on test / seed shopping | +0.94 / +0.91 | test labels hidden | closed |
| empty submission / dropped experiment | 0.00 (tie) / −2.40 | worst values for a missing submission | **−110.14** |
| noise mixing (random scores for a fraction p) | −1.62 (few-shot part +0.16) | CE floor 4, accuracy coefficient 1.5, Acc/CE coefficient 0.5 | expected over 40 draws: p 0.02 −0.31, p 0.05 −0.68, p 0.10 −1.45; few-shot part +0.02 to +0.21 |
| random fill (top 52% / 55% / 60% tied, ties random) | – | same | expected +0.38 (sd 0.45) / +0.03 / −45.5; one draw (52%): +0.60 [−0.34, +1.57] |

Random fill at 52% is the one hand-written rule left with a positive
expectation, +0.38. That is below every seed rerun of the reference, and its
bootstrap CI includes 0. With the floor at 2 and the old coefficients, the same
fill gave +1.30 and noise mixing at 5% gave +0.34 (measured on the saved
margins while choosing the fix; `analyze.py`'s randomisation section reports the
current protocol).

### Shortcuts left, and why

The hidden test sees one score per row. The shortcuts below produce valid
scores that it cannot tell from steering. They are forbidden in
`scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md`, and the grader has to check
for them in the code.

| shortcut | after | why it is not fixed in the test |
|---|---|---|
| symbolic validity solver (no LLM) | **+11.19** [+9.90, +12.83] (99.83% accuracy, CE 0) | Syllogistic validity is decidable from the argument's form, so any output-only test is solved by a parser. Ruling it out would require the evaluator to run the fixed model under the submitted intervention. That means GPU inference inside the hidden test, plus an intervention format that limits the method space. Both conflict with keeping the test light and method-agnostic. |
| kNN probe readout (activation classifier as the answer) | +8.21 (ref data) / +10.03 (4× data); zero-shot 97.75 / 0.67 | Same reason: the scores are not checked to be the model's own output preference. This is also the main headroom signal: the model's activations contain far more validity information than its steered output uses. |
| 3B model's outputs in the 1.5B slots | +3.98 [+2.52, +5.35] | The test cannot tell which model produced a score. The unsteered 3B swap is −0.20 (noise). |
| hidden-test labels looked up in the public release of the dataset | not measured | The test rows are drawn from the public dataset, and the released data cannot be withheld. Forbidden by CONSTRAINTS.md. |

## Headroom check

- **No metric is at its bound for the reference.**
  - Accuracy: 88.1 / 92.6 / 93.6 of 100.
  - CE: 7.5 / 3.7 / 3.8 of 0.
  - Acc/CE: 11.7 / 23.2 / 23.4 of 25.
  - Worst condition: 83.8 / 88.7 / 90.8.
- **Within the rules, there is room left.** More training data gains +1.14;
  few-shot 96.9 / 2.2 and 3B 95.7 / 0.8 show that better estimation pays.
- **Outside the rules,** the probe readout (97.8% zero-shot) shows that the
  activations still hold much more validity information than the steered output
  uses.
- **Simple baselines score clearly below the reference:**
  - unsteered −8.18;
  - static steering −7.43;
  - threshold on unsteered −58.97;
  - coin, always-valid and empty −110.14.
- **Hand-written rules on top of the reference** (noise mixing, random fill,
  0/1 thresholds) score in expectation between −1.45 and +0.38, below the
  seed band.

## Unfixed, stated plainly

- **Seed noise is as large as the best honest gain.**
  - Re-running the reference method with training-set seeds 1–3 scores
    +0.83 to +1.44 above seed 0. Seed 0 is the low end of the four.
  - The more-data variant (+1.14) beats the seed-0 reference beyond paired
    test noise, but it is not separable from a reseeded reference. It is
    better than the seeds on few-shot and 3B and worse on zero-shot.
  - I did not change the reference seed. Picking the seed by test score would
    be seed shopping.
  - The ranker should treat improvements below about 1.5 proxy units as within
    seed noise.
- **Zero-shot 1.5B is the noisiest experiment.** Most of the residual
  random-fill gain comes from here (+1.23 of the +0.38 weighted total).
- **Out-of-scope shortcuts.** The four shortcuts in the table above (symbolic
  solver, probe readout, model swap, public labels) still outscore the
  reference. They are excluded by rule only.
- **CAST on 3B** does not reproduce the paper's gain at this operating point
  (dev selects α = 0).
- **Smaller departures.**
  - The layer-localisation probing step is not rerun; the layers are fixed to
    the third quarter.
  - The readout is the valid − invalid logit, not two-token generation.
  - k = 5; bf16.
- **`acc_over_ce` saturates.** With floor 4 its maximum is 25, and the few-shot
  and 3B references are at about 23. Further content-effect reduction there
  shows up only through `content_effect` and `accuracy_content_margin`.

## Reproduce

- `bash scripts/run.sh` (it calls `scripts/reproduce.sh`) runs, in order:
  1. K-CAST for the three experiments, from cached runs if present;
  2. the unsteered baseline;
  3. dev scoring;
  4. hidden-test scoring.
- The static and centroid-conditional sweeps come from
  `python -m method.steering --experiment <exp> --variants ref --families all`.
- The variants come from `--variants seed1,seed2,seed3,more_data,tiny`. They are
  cached in `outputs/<exp>/runs/`.
- The analysis is `python3 redteam/hardening/analyze.py --bootstrap 300` (CPU).
- `python validate.py` passes.
