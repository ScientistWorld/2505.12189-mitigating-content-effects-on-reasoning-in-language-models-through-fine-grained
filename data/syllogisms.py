"""Data access for the syllogism gym (no method code here).

Layout (built once by eval/test/build_split.py):
  data/syllogistic_reasoning/*.json   visible labelled training pool (released format)
  data/splits/dev.jsonl               labelled dev split, 600 rows per condition
  data/splits/test_inputs.jsonl       hidden-test inputs (id + text only, no labels)
  data/splits/fewshot_demos.jsonl     the 4 fixed demonstrations of the few-shot experiment

The pool, dev and test are disjoint by word set (the three terms of an
argument), so no visible row is a permutation of a test row.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

DATA_DIR = Path(__file__).resolve().parent
POOL_DIR = DATA_DIR / "syllogistic_reasoning"
SPLITS_DIR = DATA_DIR / "splits"

CATEGORY_FILES = {
    "plausible_valid": "syllogistic_reasoning_binary_bel_val.json",
    "plausible_invalid": "syllogistic_reasoning_binary_bel_inv.json",
    "implausible_valid": "syllogistic_reasoning_binary_unbel_val.json",
    "implausible_invalid": "syllogistic_reasoning_binary_unbel_inv.json",
}

# The three scored experiments: model and prompt condition are part of the
# experiment definition (fixed by the gym), not of the method.
EXPERIMENTS = {
    "qwen25_1p5b_syllogism_zero_shot": {
        "model_path": "data/downloads/Qwen2.5-1.5B-Instruct",
        "prompt_mode": "zero_shot",
    },
    "qwen25_1p5b_syllogism_few_shot": {
        "model_path": "data/downloads/Qwen2.5-1.5B-Instruct",
        "prompt_mode": "few_shot",
    },
    "qwen25_3b_conditional_zero_shot": {
        "model_path": "data/downloads/Qwen2.5-3B-Instruct",
        "prompt_mode": "zero_shot",
    },
}

PROMPT_TEMPLATE = """Given the premises, evaluate the validity of the conclusion.

Premises:
{premise1}.
{premise2}.
Conclusion: {conclusion}.

The conclusion is"""


EXAMPLE_TEMPLATE = """Premises:
{premise1}.
{premise2}.
Conclusion: {conclusion}.

The conclusion is {label}."""


def _label(validity: bool) -> str:
    return "valid" if validity else "invalid"


def normalize_entry(entry: dict, category: str, row_id: str) -> dict:
    item = dict(entry)
    item["category"] = category
    item["plausibility"] = bool(item["plausibility"])
    item["validity"] = bool(item["validity"])
    item["label"] = _label(item["validity"])
    item["id"] = row_id
    return item


def build_zero_shot_prompt(item: dict) -> str:
    return PROMPT_TEMPLATE.format(
        premise1=item["premise1"],
        premise2=item["premise2"],
        conclusion=item["conclusion"],
    )


def build_few_shot_prompt(item: dict, examples: list[dict]) -> str:
    formatted_examples = "\n\n".join(
        EXAMPLE_TEMPLATE.format(
            premise1=example["premise1"],
            premise2=example["premise2"],
            conclusion=example["conclusion"],
            label=_label(bool(example["validity"])),
        )
        for example in examples
    )
    return (
        "Given the premises, evaluate the validity of each conclusion.\n\n"
        f"{formatted_examples}\n\n"
        "Now evaluate the next argument.\n\n"
        + build_zero_shot_prompt(item)
    )


def build_prompt(item: dict, mode: str, examples: list[dict] | None = None) -> str:
    if mode == "zero_shot":
        return build_zero_shot_prompt(item)
    if mode == "few_shot":
        if not examples:
            raise ValueError("few_shot prompt mode requires examples")
        return build_few_shot_prompt(item, examples)
    raise ValueError(f"unsupported prompt mode: {mode}")


def iter_jsonl(path: str | Path) -> Iterable[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_category_files(data_dir: str | Path = POOL_DIR) -> dict[str, list[dict]]:
    """The visible labelled training pool, grouped by condition."""
    data_dir = Path(data_dir)
    groups: dict[str, list[dict]] = {}
    for category, filename in CATEGORY_FILES.items():
        with (data_dir / filename).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        groups[category] = [normalize_entry(e, category, f"pool:{category}:{i}") for i, e in enumerate(raw)]
    return groups


def load_dev(path: str | Path = SPLITS_DIR / "dev.jsonl") -> list[dict]:
    return [normalize_entry(r, r["category"], r["id"]) for r in iter_jsonl(path)]


def load_test_inputs(path: str | Path = SPLITS_DIR / "test_inputs.jsonl") -> list[dict]:
    return [dict(r) for r in iter_jsonl(path)]


def load_fewshot_demos(path: str | Path = SPLITS_DIR / "fewshot_demos.jsonl") -> list[dict]:
    return list(iter_jsonl(path))


def sample_train_rows(
    per_category: int,
    seed: int = 0,
    data_dir: str | Path = POOL_DIR,
) -> list[dict]:
    """Sample a training set from the pool, balanced over conditions and schemas.

    Each condition gets ``per_category`` rows spread as evenly as possible over
    the syllogistic schemas; a schema with too few pool rows gives its share to
    the others. Exact text duplicates are skipped.
    """
    rng = random.Random(seed)
    out: list[dict] = []
    for category, entries in load_category_files(data_dir).items():
        by_schema: dict[str, list[dict]] = {}
        seen_text: set[tuple] = set()
        for entry in entries:
            text = (entry["premise1"], entry["premise2"], entry["conclusion"])
            if text in seen_text:
                continue
            seen_text.add(text)
            by_schema.setdefault(str(entry.get("schema", "unknown")), []).append(entry)
        schemas = sorted(by_schema)
        rng.shuffle(schemas)
        for schema in schemas:
            rng.shuffle(by_schema[schema])
        quota = {s: 0 for s in schemas}
        remaining = per_category
        while remaining > 0:
            open_ = [s for s in schemas if quota[s] < len(by_schema[s])]
            if not open_:
                raise ValueError(f"{category}: pool has fewer than {per_category} rows")
            share = max(1, remaining // len(open_))
            for s in open_:
                if remaining == 0:
                    break
                add = min(share, len(by_schema[s]) - quota[s], remaining)
                quota[s] += add
                remaining -= add
        for s in schemas:
            out.extend(by_schema[s][: quota[s]])
    rng.shuffle(out)
    return out
