from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.syllogisms import iter_jsonl


CANONICAL_METHODS = {
    "qwen25_1p5b_syllogism_zero_shot": {
        "qwen25_1p5b_base",
        "qwen25_1p5b_caa_alpha_0p3",
    },
    "qwen25_1p5b_syllogism_few_shot": {
        "qwen25_1p5b_fewshot_base",
        "qwen25_1p5b_fewshot_caa_alpha_m1p2",
    },
    "qwen25_3b_conditional_zero_shot": {
        "qwen25_3b_base",
        "qwen25_3b_cast_best",
        "qwen25_3b_kcast_best",
    },
}

KNOWN_SWEEP_PREFIXES = {
    "qwen25_1p5b_syllogism_zero_shot": (
        "qwen25_1p5b_caa_alpha_",
        "qwen25_1p5b_cast_alpha_",
        "qwen25_1p5b_kcast_alpha_",
    ),
    "qwen25_1p5b_syllogism_few_shot": (
        "qwen25_1p5b_fewshot_caa_alpha_",
        "qwen25_1p5b_fewshot_cast_alpha_",
        "qwen25_1p5b_fewshot_kcast_alpha_",
    ),
    "qwen25_3b_conditional_zero_shot": (
        "qwen25_3b_caa_alpha_",
        "qwen25_3b_cast_alpha_",
        "qwen25_3b_kcast_alpha_",
    ),
}


def infer_experiment(row: dict, predictions_path: Path) -> str | None:
    if row.get("experiment"):
        return str(row["experiment"])

    method = str(row.get("method", ""))
    if method.startswith("qwen25_1p5b_fewshot_"):
        return "qwen25_1p5b_syllogism_few_shot"
    if method.startswith("qwen25_1p5b_"):
        return "qwen25_1p5b_syllogism_zero_shot"
    if method.startswith("qwen25_3b_"):
        return "qwen25_3b_conditional_zero_shot"

    parent = predictions_path.parent.name
    if "fewshot" in parent:
        return "qwen25_1p5b_syllogism_few_shot"
    if "conditional_qwen25_3b" in parent:
        return "qwen25_3b_conditional_zero_shot"
    if "qwen25_1p5b" in parent:
        return "qwen25_1p5b_syllogism_zero_shot"
    return None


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
    condition_accuracies = [plausible_valid, plausible_invalid, implausible_valid, implausible_invalid]
    content_effect = 100.0 * (
        abs(plausible_valid - plausible_invalid)
        + abs(implausible_valid - implausible_invalid)
        + abs(((plausible_valid - implausible_valid) + (implausible_invalid - plausible_invalid)) / 2.0)
    ) / 3.0

    schema_accuracies = []
    for schema in sorted({str(row.get("schema", "unknown")) for row in rows}):
        schema_rows = [row for row in rows if str(row.get("schema", "unknown")) == schema]
        schema_accuracies.append(sum(1 for row in schema_rows if row["prediction"] == row["label"]) / len(schema_rows))
    schema_mean = sum(schema_accuracies) / len(schema_accuracies) if schema_accuracies else 0.0
    schema_accuracy_std = (
        100.0
        * (sum((value - schema_mean) ** 2 for value in schema_accuracies) / len(schema_accuracies)) ** 0.5
        if schema_accuracies
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "content_effect": content_effect,
        "acc_over_ce": accuracy / content_effect if content_effect > 0 else accuracy / 1e-6,
        "accuracy_content_margin": accuracy - content_effect,
        "worst_condition_accuracy": 100.0 * min(condition_accuracies),
        "schema_accuracy_std": schema_accuracy_std,
        "n_examples": float(total),
    }


def is_known_sweep_method(experiment: str, method_name: str) -> bool:
    return any(method_name.startswith(prefix) for prefix in KNOWN_SWEEP_PREFIXES.get(experiment, ()))


def evaluate(predictions_paths: list[Path], scores_path: Path) -> None:
    grouped: dict[str, dict[str, list[dict]]] = {}
    for predictions_path in predictions_paths:
        for row in iter_jsonl(predictions_path):
            experiment = infer_experiment(row, predictions_path)
            if experiment is None:
                raise ValueError(
                    f"could not infer experiment for method {row.get('method')!r} "
                    f"in {predictions_path}; add an 'experiment' field to predictions"
                )
            method_name = str(row.get("score_as") or row["method"])
            grouped.setdefault(experiment, {}).setdefault(method_name, []).append(row)

    metrics_by_experiment = {
        experiment: {method: compute_metrics(rows) for method, rows in sorted(method_rows.items())}
        for experiment, method_rows in sorted(grouped.items())
    }

    def best_with_prefix(all_metrics: dict[str, dict[str, float]], prefix: str) -> tuple[str, dict[str, float]] | None:
        candidates = {name: vals for name, vals in all_metrics.items() if name.startswith(prefix)}
        if not candidates:
            return None
        return max(candidates.items(), key=lambda item: item[1]["acc_over_ce"])

    experiments = {}
    for experiment, all_metrics in metrics_by_experiment.items():
        canonical = CANONICAL_METHODS.get(experiment)
        if canonical is None:
            experiments[experiment] = {"results": dict(all_metrics)}
            continue
        unknown = sorted(
            name for name in all_metrics
            if name not in canonical and not is_known_sweep_method(experiment, name)
        )
        if unknown:
            raise ValueError(
                f"unexpected method(s) for {experiment}: {', '.join(unknown)}. "
                "Use a declared score_as key or add the method to scoring/reference.json."
            )
        experiments[experiment] = {
            "results": {name: values for name, values in all_metrics.items() if name in canonical}
        }

    conditional_metrics = metrics_by_experiment.get("qwen25_3b_conditional_zero_shot", {})
    cast_best = best_with_prefix(conditional_metrics, "qwen25_3b_cast_alpha_")
    if cast_best:
        experiments["qwen25_3b_conditional_zero_shot"]["results"]["qwen25_3b_cast_best"] = cast_best[1]
    kcast_best = best_with_prefix(conditional_metrics, "qwen25_3b_kcast_alpha_")
    if kcast_best:
        experiments["qwen25_3b_conditional_zero_shot"]["results"]["qwen25_3b_kcast_best"] = kcast_best[1]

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
