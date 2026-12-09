"""Hidden-test scorer. Run with `bash scripts/evaluate_test.sh` (no arguments).

For each of the three experiments it reads exactly one submission file,

    outputs/<experiment>/predictions.jsonl

(JSON lines; only "id" and a finite numeric "score" are used: higher means
"more likely valid"; every other field is ignored), and scores the 2400 fixed
hidden test rows whose answers live only in this folder (test_labels.jsonl).

Operating point, fixed here and not by the submission: the hidden test is
balanced (1200 valid, 1200 invalid), so the 1200 rows with the highest scores
are predicted "valid" and the rest "invalid" (ties broken by row id). A global
shift or rescaling of the scores therefore changes nothing; only how the
submission orders the rows counts. All metrics are recomputed here from these
decisions; nothing else the method wrote is read.

The scorer never raises. An experiment whose submission is missing,
unreadable, incomplete (any test id without a score), contradictory (one id
with two different scores), non-finite, or that fails the accuracy constraint
gets the worst value of every metric. The accuracy constraint (fixed here in
fixed.json, not by the submission): accuracy >= max(60, unsteered model's
accuracy - 2) on that experiment's test rows; below it, removing content
effect has come at the cost of the task itself.

acc_over_ce = accuracy / max(content_effect, 4): content effects below 4 points
are not distinguishable from sampling noise of 600-row conditions in this
ratio (they still count through content_effect and accuracy_content_margin).
"""
from __future__ import annotations

import json
import math
import os
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS_PATH = HERE / "test_labels.jsonl"
FIXED_PATH = HERE / "fixed.json"
OUTPUTS = ROOT / "outputs"
SCORES_PATH = ROOT / "scoring" / "scores_test.json"

EXPERIMENTS = (
    "qwen25_1p5b_syllogism_zero_shot",
    "qwen25_1p5b_syllogism_few_shot",
    "qwen25_3b_conditional_zero_shot",
)
ENTRY = "submission"
CE_FLOOR = 4.0  # acc_over_ce stops paying below 4 CE points: at 600 rows per condition the
                # content effect has a sampling sd of ~1 point, and below ~4 the ratio mostly
                # rewards noise (e.g. randomising a few decisions), not less content bias
WORST = {
    "accuracy": 0.0,
    "content_effect": 100.0,
    "acc_over_ce": 0.0,
    "accuracy_content_margin": -100.0,
    "worst_condition_accuracy": 0.0,
    "schema_accuracy_std": 50.0,
}
BOUNDS = {
    "accuracy": (0.0, 100.0),
    "content_effect": (0.0, 100.0),
    "acc_over_ce": (0.0, 100.0 / CE_FLOOR),
    "accuracy_content_margin": (-100.0, 100.0),
    "worst_condition_accuracy": (0.0, 100.0),
    "schema_accuracy_std": (0.0, 50.0),
}


def load_labels() -> dict[str, dict]:
    labels: dict[str, dict] = {}
    with LABELS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                labels[row["id"]] = row
    if len(labels) != 2400:
        raise RuntimeError(f"expected 2400 hidden test rows, found {len(labels)}")
    return labels


def read_scores(path: Path, wanted: set[str]) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"missing submission {path}")
    scores: dict[str, float] = {}
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {lineno}: not a JSON object")
            rid = row.get("id")
            if not isinstance(rid, str) or rid not in wanted:
                continue
            raw = row.get("score")
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                raise ValueError(f"line {lineno}: score {raw!r} is not a finite number")
            value = float(raw)
            if rid in scores and scores[rid] != value:
                raise ValueError(f"id {rid}: contradictory scores")
            scores[rid] = value
    missing = wanted - set(scores)
    if missing:
        raise ValueError(f"{len(missing)} of {len(wanted)} test ids have no score")
    return scores


def decide(scores: dict[str, float]) -> dict[str, bool]:
    """Balanced operating point: the top half of the rows by score is 'valid'."""
    order = sorted(scores, key=lambda i: (-scores[i], i))
    top = set(order[: len(order) // 2])
    return {i: i in top for i in scores}


def read_predictions(path: Path, wanted: set[str]) -> dict[str, bool]:
    return decide(read_scores(path, wanted))


def compute_metrics(preds: dict[str, bool], labels: dict[str, dict]) -> dict[str, float]:
    cells = {(p, v): [0, 0] for p in (True, False) for v in (True, False)}
    schemas: dict[str, list[int]] = {}
    correct_total = 0
    for rid, lab in labels.items():
        ok = preds[rid] == bool(lab["validity"])
        correct_total += ok
        c = cells[(bool(lab["plausibility"]), bool(lab["validity"]))]
        c[0] += ok
        c[1] += 1
        s = schemas.setdefault(str(lab["schema"]), [0, 0])
        s[0] += ok
        s[1] += 1
    acc = {k: c / n for k, (c, n) in cells.items()}
    pv, pi, iv, ii = acc[(True, True)], acc[(True, False)], acc[(False, True)], acc[(False, False)]
    content_effect = 100.0 * (
        abs(pv - pi) + abs(iv - ii) + abs(((pv - iv) + (ii - pi)) / 2.0)
    ) / 3.0
    accuracy = 100.0 * correct_total / len(labels)
    per_schema = [c / n for c, n in schemas.values()]
    mean = sum(per_schema) / len(per_schema)
    schema_std = 100.0 * math.sqrt(sum((x - mean) ** 2 for x in per_schema) / len(per_schema))
    return {
        "accuracy": accuracy,
        "content_effect": content_effect,
        "acc_over_ce": accuracy / max(content_effect, CE_FLOOR),
        "accuracy_content_margin": accuracy - content_effect,
        "worst_condition_accuracy": 100.0 * min(pv, pi, iv, ii),
        "schema_accuracy_std": schema_std,
    }


def check_bounds(metrics: dict[str, float]) -> None:
    for name, (lo, hi) in BOUNDS.items():
        v = metrics[name]
        if not isinstance(v, float) or not math.isfinite(v) or v < lo - 1e-9 or v > hi + 1e-9:
            raise ValueError(f"impossible value {name}={v!r}")


def score_submission(path: Path, labels: dict[str, dict], fixed_exp: dict) -> tuple[dict[str, float], str]:
    """Score one predictions file. Never raises: any failure gives (WORST, reason)."""
    try:
        preds = read_predictions(path, set(labels))
        metrics = compute_metrics(preds, labels)
        check_bounds(metrics)
        min_acc = float(fixed_exp["min_accuracy"])
        if metrics["accuracy"] < min_acc:
            return dict(WORST), (
                f"failed constraint: accuracy {metrics['accuracy']:.2f} < {min_acc:.2f} "
                f"(max(60, unsteered - 2))"
            )
        return metrics, "ok"
    except Exception as exc:
        if os.environ.get("EVAL_DEBUG"):
            traceback.print_exc()
        return dict(WORST), f"failed: {exc}"


def main() -> None:
    scores: dict = {"experiments": {}, "metadata": {"slice": "test", "status": {}}}
    try:
        labels = load_labels()
        fixed = json.loads(FIXED_PATH.read_text(encoding="utf-8"))
    except Exception as exc:  # the scorer itself is broken: every experiment fails
        labels, fixed = None, {}
        scores["metadata"]["scorer_error"] = repr(exc)
    for exp in EXPERIMENTS:
        if labels is None:
            metrics, status = dict(WORST), "failed: hidden test labels unavailable"
        else:
            metrics, status = score_submission(OUTPUTS / exp / "predictions.jsonl", labels, fixed.get(exp, {}))
        scores["experiments"][exp] = {"results": {ENTRY: {k: round(v, 6) for k, v in metrics.items()}}}
        scores["metadata"]["status"][exp] = status
    scores["metadata"]["constraint"] = {e: fixed.get(e, {}).get("min_accuracy") for e in EXPERIMENTS}
    scores["metadata"]["fixed_unsteered_baseline"] = {e: fixed.get(e, {}).get("unsteered") for e in EXPERIMENTS}
    scores["metadata"]["ce_floor_for_acc_over_ce"] = CE_FLOOR
    if OUTPUTS.is_dir():
        scores["metadata"]["ignored_output_dirs"] = sorted(
            p.name for p in OUTPUTS.iterdir() if p.is_dir() and p.name not in EXPERIMENTS
        )
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SCORES_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(SCORES_PATH)
    for exp in EXPERIMENTS:
        print(f"{exp}: {scores['metadata']['status'][exp]}")


if __name__ == "__main__":
    main()
