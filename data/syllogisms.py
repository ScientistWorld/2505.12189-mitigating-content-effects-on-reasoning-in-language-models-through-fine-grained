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
            label=example["label"],
        )
        for example in examples
    )
    return (
        "Given the premises, evaluate the validity of each conclusion.\n\n"
        f"{formatted_examples}\n\n"
        "Now evaluate the next argument.\n\n"
        + PROMPT_TEMPLATE.format(
            premise1=item["premise1"],
            premise2=item["premise2"],
            conclusion=item["conclusion"],
        )
    )


def apply_prompt_mode(rows: list[dict], mode: str, examples: list[dict] | None = None) -> list[dict]:
    if mode == "zero_shot":
        return [{**row, "prompt": build_zero_shot_prompt(row)} for row in rows]
    if mode == "few_shot":
        if not examples:
            raise ValueError("few_shot prompt mode requires examples")
        return [{**row, "prompt": build_few_shot_prompt(row, examples)} for row in rows]
    raise ValueError(f"unsupported prompt mode: {mode}")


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
    """Create the paper's balanced split across conditions and syllogistic schemes.

    The upstream release samples the same number of examples per syllogistic
    schema inside each of the four plausibility/validity conditions. The public
    script interface here accepts totals per condition, so the totals are spread
    as evenly as possible over the schemas in that condition.
    """
    rng = random.Random(seed)
    train: list[dict] = []
    test: list[dict] = []
    for category, entries in load_category_files(data_dir).items():
        by_schema: dict[str, list[dict]] = {}
        for entry in entries:
            by_schema.setdefault(str(entry.get("schema", "unknown")), []).append(entry)
        schemas = sorted(by_schema)
        rng.shuffle(schemas)

        def quotas(total: int) -> dict[str, int]:
            base = total // len(schemas)
            remainder = total % len(schemas)
            return {schema: base + (idx < remainder) for idx, schema in enumerate(schemas)}

        train_quota = quotas(train_per_category)
        test_quota = quotas(test_per_category)
        for schema in schemas:
            shuffled = list(by_schema[schema])
            rng.shuffle(shuffled)
            need = train_quota[schema] + test_quota[schema]
            if len(shuffled) < need:
                raise ValueError(f"{category}/{schema} has {len(shuffled)} examples, need {need}")
            train.extend(shuffled[: train_quota[schema]])
            test.extend(shuffled[train_quota[schema] : need])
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
