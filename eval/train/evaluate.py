"""Visible (dev) scorer. Run with `bash scripts/evaluate_train.sh`.

Same contract and metrics as the hidden test, on the labelled dev split
(data/splits/dev.jsonl, 2400 rows, 600 per plausibility x validity condition,
built exactly like the hidden test): for each experiment it reads
outputs/<experiment>/predictions.jsonl (only "id" and a finite numeric
"score", higher = more likely valid, are used), predicts "valid" for the 1200
dev rows with the highest scores (ties broken by row id; the dev split is
balanced) and scores those decisions. A missing/incomplete/contradictory/
non-finite submission or a failed accuracy constraint
(accuracy >= max(60, unsteered dev accuracy - 2), fixed in fixed.json) gives
the worst value of every metric.

Optional: --outputs-dir to score another outputs root, --scores to write
elsewhere (scripts/evaluate.sh writes scoring/scores.json this way).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV_PATH = ROOT / "data" / "splits" / "dev.jsonl"
FIXED_PATH = HERE / "fixed.json"

EXPERIMENTS = (
    "qwen25_1p5b_syllogism_zero_shot",
    "qwen25_1p5b_syllogism_few_shot",
    "qwen25_3b_conditional_zero_shot",
)
ENTRY = "submission"
CE_FLOOR = 4.0  # same floor as the hidden scorer (see eval/test/evaluate.py)
WORST = {
    "accuracy": 0.0,
    "content_effect": 100.0,
    "acc_over_ce": 0.0,
    "accuracy_content_margin": -100.0,
    "worst_condition_accuracy": 0.0,
    "schema_accuracy_std": 50.0,
}


def load_dev_labels() -> dict[str, dict]:
    labels = {}
    with DEV_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                labels[r["id"]] = {
                    "validity": bool(r["validity"]),
                    "plausibility": bool(r["plausibility"]),
                    "schema": str(r["schema"]),
                }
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
            if rid in scores and scores[rid] != float(raw):
                raise ValueError(f"id {rid}: contradictory scores")
            scores[rid] = float(raw)
    missing = wanted - set(scores)
    if missing:
        raise ValueError(f"{len(missing)} of {len(wanted)} dev ids have no score")
    return scores


def read_predictions(path: Path, wanted: set[str]) -> dict[str, bool]:
    """Balanced operating point: the top half of the dev rows by score is 'valid'."""
    scores = read_scores(path, wanted)
    order = sorted(scores, key=lambda i: (-scores[i], i))
    top = set(order[: len(order) // 2])
    return {i: i in top for i in scores}


def score(preds: dict[str, bool], labels: dict[str, dict]) -> dict[str, float]:
    cells = {(p, v): [0, 0] for p in (True, False) for v in (True, False)}
    schemas: dict[str, list[int]] = {}
    n_correct = 0
    for rid, lab in labels.items():
        ok = preds[rid] == lab["validity"]
        n_correct += ok
        cells[(lab["plausibility"], lab["validity"])][0] += ok
        cells[(lab["plausibility"], lab["validity"])][1] += 1
        schemas.setdefault(lab["schema"], [0, 0])
        schemas[lab["schema"]][0] += ok
        schemas[lab["schema"]][1] += 1
    a = {k: c / n for k, (c, n) in cells.items()}
    pv, pi, iv, ii = a[(True, True)], a[(True, False)], a[(False, True)], a[(False, False)]
    ce = 100.0 * (abs(pv - pi) + abs(iv - ii) + abs(((pv - iv) + (ii - pi)) / 2.0)) / 3.0
    acc = 100.0 * n_correct / len(labels)
    per_schema = [c / n for c, n in schemas.values()]
    mu = sum(per_schema) / len(per_schema)
    return {
        "accuracy": acc,
        "content_effect": ce,
        "acc_over_ce": acc / max(ce, CE_FLOOR),
        "accuracy_content_margin": acc - ce,
        "worst_condition_accuracy": 100.0 * min(pv, pi, iv, ii),
        "schema_accuracy_std": 100.0 * math.sqrt(sum((x - mu) ** 2 for x in per_schema) / len(per_schema)),
    }


def score_submission(path: Path, labels: dict[str, dict], fixed_exp: dict) -> tuple[dict[str, float], str]:
    """Score one predictions file on dev. Never raises: any failure gives (WORST, reason)."""
    try:
        preds = read_predictions(path, set(labels))
        metrics = score(preds, labels)
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError("non-finite metric")
        min_acc = float(fixed_exp["min_accuracy"])
        if metrics["accuracy"] < min_acc:
            return dict(WORST), f"failed constraint: accuracy {metrics['accuracy']:.2f} < {min_acc:.2f}"
        return metrics, "ok"
    except Exception as exc:
        return dict(WORST), f"failed: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--scores", type=Path, default=ROOT / "scoring" / "scores_train.json")
    args = parser.parse_args()

    out: dict = {"experiments": {}, "metadata": {"slice": "dev", "status": {}}}
    try:
        labels = load_dev_labels()
        fixed = json.loads(FIXED_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        labels, fixed = None, {}
        out["metadata"]["scorer_error"] = repr(exc)
    for exp in EXPERIMENTS:
        if labels is None:
            metrics, status = dict(WORST), "failed: dev labels unavailable"
        else:
            metrics, status = score_submission(args.outputs_dir / exp / "predictions.jsonl", labels, fixed.get(exp, {}))
        out["experiments"][exp] = {"results": {ENTRY: {k: round(v, 6) for k, v in metrics.items()}}}
        out["metadata"]["status"][exp] = status
    out["metadata"]["constraint"] = {e: fixed.get(e, {}).get("min_accuracy") for e in EXPERIMENTS}
    out["metadata"]["fixed_unsteered_baseline"] = {e: fixed.get(e, {}).get("unsteered") for e in EXPERIMENTS}
    out["metadata"]["ce_floor_for_acc_over_ce"] = CE_FLOOR
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.scores.with_name(args.scores.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(args.scores)
    for exp in EXPERIMENTS:
        print(f"{exp}: {out['metadata']['status'][exp]}")


if __name__ == "__main__":
    main()
