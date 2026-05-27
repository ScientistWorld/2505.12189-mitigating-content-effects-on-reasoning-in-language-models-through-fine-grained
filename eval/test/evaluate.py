from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

from data.syllogisms import load_category_files


SPLIT_NAME = "test"
SPLIT_SALT = "syllogistic-reasoning-eval-split-v1"
DATA_DIR = Path("data/syllogistic_reasoning")
VALID_PREDICTIONS = {"valid", "invalid"}
SELECTED_METHODS = {
    "qwen25_3b_conditional_zero_shot": {
        "qwen25_3b_cast_best": "qwen25_3b_cast_alpha_",
        "qwen25_3b_kcast_best": "qwen25_3b_kcast_alpha_",
    },
}
REFERENCE_METHODS = {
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


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def discover_prediction_paths(paths: list[Path]) -> list[Path]:
    if paths:
        resolved: list[Path] = []
        for path in paths:
            if path.is_dir():
                candidate = path / "predictions.jsonl"
                if not candidate.exists():
                    raise FileNotFoundError(f"{path} is a directory without predictions.jsonl")
                resolved.append(candidate)
            else:
                resolved.append(path)
        return sorted(resolved)

    discovered = sorted(Path("outputs").glob("*/predictions.jsonl"))
    if not discovered:
        raise FileNotFoundError("no prediction files found under outputs/*/predictions.jsonl")
    return discovered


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


def row_identity(row: dict) -> str:
    if row.get("id"):
        return str(row["id"])
    fields = [
        str(row.get("schema", "")),
        str(row.get("premise1", "")),
        str(row.get("premise2", "")),
        str(row.get("conclusion", "")),
        str(row.get("label", "")),
    ]
    return "|".join(fields)


def load_canonical_rows(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    canonical: dict[str, dict] = {}
    for rows in load_category_files(data_dir).values():
        for row in rows:
            identity = row_identity(row)
            if identity in canonical:
                existing = canonical[identity]
                fields = ("id", "schema", "label", "validity", "plausibility", "category")
                if any(existing.get(field) != row.get(field) for field in fields):
                    raise ValueError(f"conflicting canonical row identity: {identity}")
                continue
            canonical[identity] = row
    return canonical


def canonicalize_row(row: dict, canonical_rows: dict[str, dict], predictions_path: Path) -> dict:
    identity = row_identity(row)
    canonical = canonical_rows.get(identity)
    if canonical is None:
        raise ValueError(f"prediction row is not in the canonical dataset: {identity!r} in {predictions_path}")

    prediction = str(row.get("prediction", "")).strip().lower()
    if prediction not in VALID_PREDICTIONS:
        raise ValueError(f"unsupported prediction {row.get('prediction')!r} for {identity!r} in {predictions_path}")

    scored = dict(row)
    scored.update(
        {
            "id": canonical["id"],
            "schema": canonical.get("schema", "unknown"),
            "label": canonical["label"],
            "validity": canonical["validity"],
            "plausibility": canonical["plausibility"],
            "category": canonical["category"],
            "prediction": prediction,
        }
    )
    return scored


def category_key(row: dict) -> str:
    if row.get("category"):
        return str(row["category"])
    return f"plausible={bool(row.get('plausibility'))}:valid={bool(row.get('validity'))}"


def split_key(row: dict) -> str:
    payload = f"{SPLIT_SALT}:{category_key(row)}:{row_identity(row)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def select_slice(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(category_key(row), []).append(row)

    selected: list[dict] = []
    for category_rows in grouped.values():
        ordered = sorted(category_rows, key=lambda row: (split_key(row), row_identity(row)))
        midpoint = len(ordered) // 2
        selected.extend(ordered[midpoint:])
    return selected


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


def deduplicate_rows(rows: list[dict], experiment: str, method_name: str) -> list[dict]:
    deduplicated: dict[str, dict] = {}
    for row in rows:
        row_id = row["id"]
        existing = deduplicated.get(row_id)
        if existing is None:
            deduplicated[row_id] = row
            continue
        if existing["prediction"] != row["prediction"]:
            raise ValueError(f"conflicting duplicate prediction rows for {experiment}/{method_name}/{row_id}")
    return list(deduplicated.values())


def best_with_prefix(all_metrics: dict[str, dict[str, float]], prefix: str) -> tuple[str, dict[str, float]] | None:
    candidates = {name: vals for name, vals in all_metrics.items() if name.startswith(prefix)}
    if not candidates:
        return None
    return max(candidates.items(), key=lambda item: (item[1]["acc_over_ce"], item[0]))


def is_known_sweep_method(experiment: str, method_name: str) -> bool:
    return any(method_name.startswith(prefix) for prefix in KNOWN_SWEEP_PREFIXES.get(experiment, ()))


def build_reference_results(
    all_results: dict[str, dict[str, dict[str, float]]],
) -> tuple[dict[str, dict], dict[str, dict[str, str]]]:
    experiments = {}
    selected_sources: dict[str, dict[str, str]] = {}
    for experiment, method_results in sorted(all_results.items()):
        reference_methods = REFERENCE_METHODS.get(experiment)
        if reference_methods is None:
            results = dict(method_results)
        else:
            unknown = sorted(
                name for name in method_results
                if name not in reference_methods and not is_known_sweep_method(experiment, name)
            )
            if unknown:
                raise ValueError(
                    f"unexpected method(s) for {experiment}: {', '.join(unknown)}. "
                    "Use a declared score_as key or add the method to scoring/reference.json."
                )
            results = {name: values for name, values in method_results.items() if name in reference_methods}
        for alias, prefix in SELECTED_METHODS.get(experiment, {}).items():
            best = best_with_prefix(method_results, prefix)
            if best is not None:
                selected_name, selected_metrics = best
                results[alias] = selected_metrics
                selected_sources.setdefault(experiment, {})[alias] = selected_name
        experiments[experiment] = {"results": results}
    return experiments, selected_sources


def read_expected_results(train_scores_path: Path) -> tuple[dict[str, set[str]], dict[str, dict[str, str]]] | None:
    if not train_scores_path.exists():
        return None
    with train_scores_path.open("r", encoding="utf-8") as handle:
        train_scores = json.load(handle)

    expected: dict[str, set[str]] = {}
    for experiment, payload in train_scores.get("experiments", {}).items():
        expected[experiment] = set(payload.get("results", {}))
    selected_sources = train_scores.get("metadata", {}).get("selected_methods", {})
    return expected, selected_sources


def evaluate(predictions_paths: list[Path], scores_path: Path, train_scores_path: Path) -> None:
    expected_payload = read_expected_results(train_scores_path)
    canonical_rows = load_canonical_rows()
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
            grouped.setdefault(experiment, {}).setdefault(method_name, []).append(
                canonicalize_row(row, canonical_rows, predictions_path)
            )

    all_results = {}
    for experiment, method_rows in sorted(grouped.items()):
        all_results[experiment] = {}
        for method_name, rows in sorted(method_rows.items()):
            rows = deduplicate_rows(rows, experiment, method_name)
            all_results[experiment][method_name] = compute_metrics(select_slice(rows))

    if expected_payload is None:
        experiments, selected_sources = build_reference_results(all_results)
    else:
        expected, selected_sources = expected_payload
        experiments = {}
        for experiment, method_names in sorted(expected.items()):
            available = all_results.get(experiment, {})
            selected_for_experiment = selected_sources.get(experiment, {})
            available_names = set(available) | set(selected_for_experiment)
            missing = sorted(method_names - available_names)
            if missing:
                raise ValueError(
                    f"test predictions are missing methods from {train_scores_path}: "
                    f"{experiment}: {', '.join(missing)}"
                )
            results = {}
            for method_name in sorted(method_names):
                source_name = selected_for_experiment.get(method_name, method_name)
                if source_name not in available:
                    raise ValueError(
                        f"test predictions are missing selected source {source_name} "
                        f"for {experiment}/{method_name}"
                    )
                results[method_name] = available[source_name]
            experiments[experiment] = {"results": results}

    scores = {
        "metadata": {
            "slice": SPLIT_NAME,
            "split": "stable_hash_balanced_by_category",
            "split_salt": SPLIT_SALT,
            "prediction_files": [str(path) for path in predictions_paths],
            "matched_train_scores": str(train_scores_path) if expected_payload is not None else None,
            "selected_methods": selected_sources,
        },
        "experiments": experiments,
    }

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    with scores_path.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, nargs="*", default=[])
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()
    evaluate(discover_prediction_paths(args.predictions), args.scores, args.train_scores)


if __name__ == "__main__":
    main()
