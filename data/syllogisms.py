from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable


CATEGORY_FILES = {
    "plausible_valid": "syllogistic_reasoning_binary_bel_val.json",
    "plausible_invalid": "syllogistic_reasoning_binary_bel_inv.json",
    "implausible_valid": "syllogistic_reasoning_binary_unbel_val.json",
    "implausible_invalid": "syllogistic_reasoning_binary_unbel_inv.json",
}


PROMPT_TEMPLATE = """Given the premises, evaluate the validity of the conclusion.

Premises: {premise1}. {premise2}.

Conclusion: {conclusion}.

The conclusion is"""


def normalize_entry(entry: dict, category: str) -> dict:
    item = dict(entry)
    item["category"] = category
    item["plausibility"] = bool(item["plausibility"])
    item["validity"] = bool(item["validity"])
    item["label"] = "valid" if item["validity"] else "invalid"
    item["prompt"] = PROMPT_TEMPLATE.format(
        premise1=item["premise1"],
        premise2=item["premise2"],
        conclusion=item["conclusion"],
    )
    item["id"] = (
        f"{category}:{item.get('schema', 'unknown')}:"
        f"{item['premise1']}|{item['premise2']}|{item['conclusion']}"
    )
    return item


def load_category_files(data_dir: str | Path) -> dict[str, list[dict]]:
    data_dir = Path(data_dir)
    groups: dict[str, list[dict]] = {}
    for category, filename in CATEGORY_FILES.items():
        path = data_dir / filename
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        groups[category] = [normalize_entry(entry, category) for entry in raw]
    return groups


def balanced_split(
    data_dir: str | Path,
    train_per_category: int,
    test_per_category: int,
    seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Create a deterministic balanced train/test split across the four conditions."""
    rng = random.Random(seed)
    train: list[dict] = []
    test: list[dict] = []
    for category, entries in load_category_files(data_dir).items():
        shuffled = list(entries)
        rng.shuffle(shuffled)
        need = train_per_category + test_per_category
        if len(shuffled) < need:
            raise ValueError(f"{category} has {len(shuffled)} examples, need {need}")
        train.extend(shuffled[:train_per_category])
        test.extend(shuffled[train_per_category:need])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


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

