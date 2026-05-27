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

## Results

The first compute job built the container and installed dependencies, but failed
before model execution. The `--alpha-values` argument began with a negative
number, so `argparse` parsed it as an option instead of as the alpha list.

## Remaining

- Run the GPU job and inspect `scoring/scores.json`.
- If the method runs but does not improve `acc_over_ce`, tune subset size, alpha
  grid, and layer scope before claiming `core_claim`.
- Expand toward the paper's full 2,400-example test split if budget allows.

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
