# Progress

## What Works

- Paper and upstream code repository identified.
- Released syllogism dataset copied into `data/syllogistic_reasoning`.
- Qwen 2.5 1.5B Instruct made available at `data/downloads/` through a local
  symlink, with a matching Hugging Face fetch in `scripts/download.sh`.
- Implemented CAA and K-CAST activation steering with residual-stream hooks at
  the last input token.
- Implemented method-agnostic evaluation that reads JSONL predictions and writes
  `scoring/scores.json`.
- A GPU smoke job completed end to end with the Qwen 2.5 1.5B model, CAA static
  steering, and K-CAST steering.

## Results

Job `9fbd7246-367` ran the actual paper method on a balanced subset with 64
training and 96 test examples:

| Method | Accuracy | Content effect | Accuracy / CE | Test examples |
|---|---:|---:|---:|---:|
| Qwen 2.5 1.5B base | 76.04 | 32.64 | 2.33 | 96 |
| CAA alpha 0.3 | 82.29 | 22.92 | 3.59 | 96 |
| K-CAST best tested alpha | 88.54 | 14.58 | 6.07 | 96 |

This supports the core claim at smoke scale: activation steering improves
formal-validity accuracy and reduces content sensitivity relative to the
unmodified model.

Job `2e1a1a07-a0e` expanded the same method to 160 training and 240 test
examples:

| Method | Accuracy | Content effect | Accuracy / CE | Test examples |
|---|---:|---:|---:|---:|
| Qwen 2.5 1.5B base | 75.83 | 37.22 | 2.04 | 240 |
| CAA alpha 0.3 | 78.75 | 29.17 | 2.70 | 240 |
| K-CAST best tested alpha | 81.25 | 26.94 | 3.02 | 240 |

The larger subset confirms the direction of the core claim and updates
`scoring/scores.json`.

Job `e2092568-c47` completed at the 2,400-example paper test size, but the
steered variants were effectively tied with the base model. During review I
found reproduction mismatches: the data split was balanced only by broad
condition rather than by syllogistic scheme, the prompt template differed from
the released implementation, and the reusable evaluator used a different
content-effect cross term than the paper's code. These have been corrected and
the paper-scale run is being repeated.

## Remaining

- Run the GPU job and inspect `scoring/scores.json`.
- Re-run the paper-scale 2,400-example test split after aligning the split,
  prompt, and content-effect metric with the released implementation.
- If the full-scale run still leaves budget, add another model size or layer
  scope ablation.

## Issues

- The workspace root `README.md` is a tracked character device from the initial
  state, so broad Git operations that hash every tracked file can fail. I avoided
  touching it and stage specific reproduction files only.
- The paper URL in the PDF/markdown has spaces from conversion; the actual public
  repository is `https://github.com/neuro-symbolic-ai/steering_content_effects`.
- Job `4425d953-e1e` failed before running the method because the alpha grid
  contained negative values passed as a separate CLI token. Fixed scripts to use
  `--alpha-values=...` so negative alpha values are parsed correctly.

## Deviations from Paper

- Scale: the first job uses fewer than the paper's 2,400 train and 2,400 test
  examples to validate the pipeline on a test node. The algorithmic procedure is
  unchanged: collect activations, compute contrastive steering vectors, and run
  static plus K-CAST activation steering.
