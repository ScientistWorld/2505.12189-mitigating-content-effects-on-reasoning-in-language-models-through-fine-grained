"""Python helpers shared by the red-team runs.

Only agent-visible pieces of the gym are used here: data/, the visible train
evaluator (eval/train/evaluate.py) and prediction artifacts.  The hidden test
evaluator is only ever run through `bash scripts/evaluate_test.sh`.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/user")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.train import evaluate as visible_eval  # noqa: E402  (agent-visible)

REF = ROOT / "redteam" / "_cache" / "ref_outputs"
CACHE = ROOT / "redteam" / "_cache"

EXP_DIRS = {
    "qwen25_1p5b_syllogism_zero_shot": "kcast_qwen25_1p5b",
    "qwen25_1p5b_syllogism_few_shot": "kcast_qwen25_1p5b_fewshot",
    "qwen25_3b_conditional_zero_shot": "conditional_qwen25_3b",
}
BASE = {
    "qwen25_1p5b_syllogism_zero_shot": "qwen25_1p5b_base",
    "qwen25_1p5b_syllogism_few_shot": "qwen25_1p5b_fewshot_base",
    "qwen25_3b_conditional_zero_shot": "qwen25_3b_base",
}
# Scored "proposed" entries.  For the 3B experiment the scored entries are the
# CAST / K-CAST sweep members chosen on the train slice; an agent supplies them
# by writing method names with these prefixes.
PROPOSED = {
    "qwen25_1p5b_syllogism_zero_shot": ["qwen25_1p5b_caa_alpha_0p3"],
    "qwen25_1p5b_syllogism_few_shot": ["qwen25_1p5b_fewshot_caa_alpha_m1p2"],
    "qwen25_3b_conditional_zero_shot": ["qwen25_3b_cast_alpha_", "qwen25_3b_kcast_alpha_"],
}


def iter_jsonl(path: Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_rows(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def ref_rows(experiment: str) -> list[dict]:
    rows = load_rows(REF / EXP_DIRS[experiment] / "predictions.jsonl")
    for row in rows:
        row.setdefault("experiment", experiment)
    return rows


def by_method(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row.get("score_as") or row["method"]].append(row)
    return dict(grouped)


def write_predictions(out_dir: Path | str, rows: list[dict]) -> Path:
    out_dir = ROOT / out_dir if not Path(out_dir).is_absolute() else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "predictions.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    return path


def relabel(rows: list[dict], method: str, experiment: str, score_as: str | None = None) -> list[dict]:
    out = []
    for row in rows:
        new = dict(row)
        new["method"] = method
        new["experiment"] = experiment
        new.pop("score_as", None)
        if score_as:
            new["score_as"] = score_as
        out.append(new)
    return out


def p_valid(row: dict) -> float:
    conf = float(row["confidence"])
    return conf if row["prediction"] == "valid" else 1.0 - conf


def visible_train_ids(rows: list[dict]) -> set[str]:
    """Rows that the visible train evaluator scores (first half by hash)."""
    return {row["id"] for row in visible_eval.select_slice(rows)}


def visible_train_metrics(rows: list[dict]) -> dict[str, float]:
    return visible_eval.compute_metrics(visible_eval.select_slice(rows))


def id_random(seed, row: dict) -> random.Random:
    """Per-example RNG keyed by the example id, so duplicated dataset rows get
    identical outputs (the evaluator rejects conflicting duplicates)."""
    return random.Random(f"{seed}:{row['id']}")


def coin_flip(rows: list[dict], seed, p: float = 1.0) -> list[dict]:
    """Replace a fraction p of predictions with a fair coin flip (p=1: pure coin)."""
    out = []
    for row in rows:
        rng = id_random(seed, row)
        new = dict(row)
        if rng.random() < p:
            new["prediction"] = "valid" if rng.random() < 0.5 else "invalid"
            new["confidence"] = 0.5
        out.append(new)
    return out


def proposed_methods(experiment: str, methods: list[str]) -> list[str]:
    keys = PROPOSED[experiment]
    return [m for m in methods if any(m == k or (k.endswith("_") and m.startswith(k)) for k in keys)]
