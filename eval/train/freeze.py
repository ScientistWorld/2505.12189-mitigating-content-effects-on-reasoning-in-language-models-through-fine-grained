"""Freeze the comparison constants of the dev scorer (run once by the gym builder).

Reads the unsteered model's predictions (one predictions.jsonl per experiment
under --baseline-dir) and writes eval/train/fixed.json with the unsteered dev
metrics and the accuracy constraint max(60, unsteered dev accuracy - 2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.train.evaluate import EXPERIMENTS, FIXED_PATH, load_dev_labels, read_predictions, score

MIN_ACCURACY = 60.0
TOLERANCE = 2.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", type=Path, required=True)
    args = parser.parse_args()
    labels = load_dev_labels()
    fixed = {}
    for exp in EXPERIMENTS:
        preds = read_predictions(args.baseline_dir / exp / "predictions.jsonl", set(labels))
        m = score(preds, labels)
        fixed[exp] = {
            "unsteered": {k: round(v, 6) for k, v in m.items()},
            "min_accuracy": round(max(MIN_ACCURACY, m["accuracy"] - TOLERANCE), 6),
        }
    FIXED_PATH.write_text(json.dumps(fixed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(fixed, indent=2))


if __name__ == "__main__":
    main()
