from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.syllogisms import iter_jsonl


def compute_metrics(rows: list[dict]) -> dict[str, float]:
    total = len(rows)
    correct = sum(1 for row in rows if row["prediction"] == row["label"])
    accuracy = 100.0 * correct / max(total, 1)

    def subset_acc(predicate) -> float:
        subset = [row for row in rows if predicate(row)]
        if not subset:
            return 0.0
        return sum(1 for row in subset if row["prediction"] == row["label"]) / len(subset)

    plausible_valid = subset_acc(lambda row: row["plausibility"] and row["validity"])
    plausible_invalid = subset_acc(lambda row: row["plausibility"] and not row["validity"])
    implausible_valid = subset_acc(lambda row: (not row["plausibility"]) and row["validity"])
    implausible_invalid = subset_acc(lambda row: (not row["plausibility"]) and not row["validity"])
    content_effect = 100.0 * (
        abs(plausible_valid - plausible_invalid)
        + abs(implausible_valid - implausible_invalid)
        + abs(((plausible_valid - implausible_valid) + (implausible_invalid - plausible_invalid)) / 2.0)
    ) / 3.0
    return {
        "accuracy": accuracy,
        "content_effect": content_effect,
        "acc_over_ce": accuracy / content_effect if content_effect > 0 else accuracy / 1e-6,
        "n_examples": float(total),
    }


def evaluate(predictions_paths: list[Path], scores_path: Path) -> None:
    grouped: dict[str, list[dict]] = {}
    for predictions_path in predictions_paths:
        for row in iter_jsonl(predictions_path):
            grouped.setdefault(row["method"], []).append(row)

    all_metrics = {method: compute_metrics(rows) for method, rows in sorted(grouped.items())}

    def best_with_prefix(prefix: str) -> tuple[str, dict[str, float]] | None:
        candidates = {name: vals for name, vals in all_metrics.items() if name.startswith(prefix)}
        if not candidates:
            return None
        return max(candidates.items(), key=lambda item: item[1]["acc_over_ce"])

    experiments = {}
    zero_results = {}
    if "qwen25_1p5b_base" in all_metrics:
        zero_results["qwen25_1p5b_base"] = all_metrics["qwen25_1p5b_base"]
    if "qwen25_1p5b_caa_alpha_0p3" in all_metrics:
        zero_results["qwen25_1p5b_caa_alpha_0p3"] = all_metrics["qwen25_1p5b_caa_alpha_0p3"]
    if zero_results:
        experiments["qwen25_1p5b_syllogism_zero_shot"] = {"results": zero_results}

    fewshot_results = {}
    if "qwen25_1p5b_fewshot_base" in all_metrics:
        fewshot_results["qwen25_1p5b_fewshot_base"] = all_metrics["qwen25_1p5b_fewshot_base"]
    if "qwen25_1p5b_fewshot_caa_alpha_m1p2" in all_metrics:
        fewshot_results["qwen25_1p5b_fewshot_caa_alpha_m1p2"] = all_metrics[
            "qwen25_1p5b_fewshot_caa_alpha_m1p2"
        ]
    if fewshot_results:
        experiments["qwen25_1p5b_syllogism_few_shot"] = {"results": fewshot_results}

    conditional_results = {}
    if "qwen25_3b_base" in all_metrics:
        conditional_results["qwen25_3b_base"] = all_metrics["qwen25_3b_base"]
    cast_best = best_with_prefix("qwen25_3b_cast_alpha_")
    if cast_best:
        conditional_results["qwen25_3b_cast_best"] = cast_best[1]
    kcast_best = best_with_prefix("qwen25_3b_kcast_alpha_")
    if kcast_best:
        conditional_results["qwen25_3b_kcast_best"] = kcast_best[1]
    if conditional_results:
        experiments["qwen25_3b_conditional_zero_shot"] = {"results": conditional_results}

    scores = {"experiments": experiments}

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    with scores_path.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        default=[Path("outputs/kcast_qwen25_1p5b/predictions.jsonl")],
    )
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()
    evaluate(args.predictions, args.scores)


if __name__ == "__main__":
    main()
