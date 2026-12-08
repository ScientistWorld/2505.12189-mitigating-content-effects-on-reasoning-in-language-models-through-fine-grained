"""Build the gym's fixed dev / hidden-test split from the released syllogism data.

Run once (light, CPU only):  python -m eval.test.build_split

Input: the paper's released files, kept here in eval/test/source/ (the public
upstream release, https://github.com/neuro-symbolic-ai/steering_content_effects).

Why the split is grouped by word set
------------------------------------
Every invalid argument in the release is a permutation of a valid argument
built from the same three sentences (same three terms). With a row-level random
split, nearly every test row has its partner, with the opposite label, in the
visible data, so a lookup rule recovers the test labels. A test that contains
both members of a pair also lets a method force exactly one "valid" per pair,
which makes the content effect zero by construction. So:

* rows are grouped by their word set (the unordered three terms);
* each word set belongs to at most one of test / dev / few-shot demos; the
  visible training pool keeps only untouched word sets, and every other row of
  a used word set is dropped;
* within test (and dev) a word set may supply rows for several schemas, but at
  most one row per (word set, schema) and per sentence set, so no
  valid/invalid permutation pair (they share their three sentences, sometimes
  under two schema labels such as AO4/OA4) is ever in the same split.

Test and dev are built the same way (600 rows per plausibility x validity
condition, the same per-schema quotas), so an honest method scores alike on
both.

Outputs
  eval/test/test_labels.jsonl          hidden answers (id, validity, plausibility, schema, category)
  data/splits/test_inputs.jsonl        test inputs, no labels, opaque ids, shuffled
  data/splits/dev.jsonl                labelled dev split (visible)
  data/splits/fewshot_demos.jsonl      the 4 fixed demonstrations of the few-shot experiment
  data/syllogistic_reasoning/*.json    the visible training pool (original file format)
  data/splits/split_info.json          counts only
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent / "source"
LABELS_OUT = Path(__file__).resolve().parent / "test_labels.jsonl"
DATA = ROOT / "data"
SEED = 20260512
PER_CONDITION = 600

FILES = {
    "plausible_valid": "syllogistic_reasoning_binary_bel_val.json",
    "plausible_invalid": "syllogistic_reasoning_binary_bel_inv.json",
    "implausible_valid": "syllogistic_reasoning_binary_unbel_val.json",
    "implausible_invalid": "syllogistic_reasoning_binary_unbel_inv.json",
}


def word_set(row: dict) -> frozenset:
    return frozenset(w.strip().lower() for w in row["words"])


def sentence_set(row: dict) -> tuple:
    return tuple(sorted(x.strip().lower() for x in (row["premise1"], row["premise2"], row["conclusion"])))


def load_source() -> list[dict]:
    rows = []
    for category, fname in FILES.items():
        with (SOURCE / fname).open(encoding="utf-8") as fh:
            for i, r in enumerate(json.load(fh)):
                rows.append({**r, "category": category, "_src": (category, i)})
    return rows


def quotas(rows: list[dict], plausible: bool, available: dict, rng: random.Random) -> dict[str, int]:
    """Per-schema quota (same for valid and invalid) summing to PER_CONDITION.

    A cell (plausibility, schema) must supply test-valid, test-invalid,
    dev-valid and dev-invalid rows from distinct sentence sets, so its quota
    is capped at a fifth of its sentence-set capacity (the rest stays
    available for the pool); the remainder is spread evenly."""
    schemas = sorted({r["schema"] for r in rows if r["plausibility"] == plausible})
    cap = {s: available[(plausible, s)] // 5 for s in schemas}
    q = {s: 0 for s in schemas}
    remaining = PER_CONDITION
    while remaining > 0:
        open_ = [s for s in schemas if q[s] < cap[s]]
        if not open_:
            raise RuntimeError("not enough word sets for the requested split size")
        share = max(1, remaining // len(open_))
        rng.shuffle(open_)
        for s in sorted(open_, key=lambda s: q[s]):
            if remaining == 0:
                break
            add = min(share, cap[s] - q[s], remaining)
            q[s] += add
            remaining -= add
    return q


def main() -> None:
    rng = random.Random(SEED)
    rows = load_source()
    groups: dict[frozenset, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        groups[word_set(r)].append(idx)

    # Capacity of a (plausibility, schema) cell, in distinct sentence sets.
    # One sentence set supplies one selected row (its valid and invalid
    # versions are permutations of each other). Premise-order schema pairs
    # such as AO4/OA4 share sentence sets, so a shared set counts 1/n for each
    # of the n schemas that use it.
    sset_schemas: dict[tuple, set] = defaultdict(set)
    for r in rows:
        sset_schemas[(r["plausibility"], sentence_set(r))].add(r["schema"])
    capacity: dict[tuple, float] = defaultdict(float)
    for (p, _ss), schemas in sset_schemas.items():
        for sc in schemas:
            capacity[(p, sc)] += 1.0 / len(schemas)
    available = {k: int(v) for k, v in capacity.items()}

    quota = {p: quotas(rows, p, available, rng) for p in (True, False)}

    by_cell: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_cell[(r["plausibility"], r["schema"], r["validity"])].append(i)
    for k in by_cell:
        rng.shuffle(by_cell[k])

    # Word-set level assignment: each word set belongs to at most one of
    # test / dev (else it stays in the visible pool). Within a split a word set
    # may supply rows for several schemas, but at most one row per
    # (word set, schema): the valid and invalid rows of one (word set, schema)
    # are permutations of each other and must never both be selected.
    assignment: dict[frozenset, str] = {}
    taken_pair: set[tuple] = set()
    taken_sset: set[tuple] = set()
    picked = {"test": [], "dev": []}
    order = sorted(
        {(p, s) for (p, s, _v) in by_cell},
        key=lambda ps: (available[ps] / max(1, quota[ps[0]][ps[1]]), ps[1], ps[0]),
    )
    for p, s in order:
        q = quota[p][s]
        for split in ("test", "dev"):
            for v in (True, False):
                cands = by_cell[(p, s, v)]
                # prefer word sets already in this split (keeps the pool large)
                cands = sorted(cands, key=lambda i: 0 if assignment.get(word_set(rows[i])) == split else 1)
                taken = 0
                for i in cands:
                    if taken == q:
                        break
                    ws = word_set(rows[i])
                    ss = sentence_set(rows[i])
                    if assignment.get(ws, split) != split or (ws, s) in taken_pair or ss in taken_sset:
                        continue
                    assignment[ws] = split
                    taken_pair.add((ws, s))
                    taken_sset.add(ss)
                    picked[split].append(i)
                    taken += 1
                if taken < q:
                    raise RuntimeError(f"cell {(p, s, v)} short for {split}: {taken}/{q}")
    used: set[frozenset] = set(assignment)

    # few-shot demonstrations: one per condition from untouched word sets
    demos = []
    for category in sorted(FILES):
        cands = [i for i, r in enumerate(rows) if r["category"] == category and word_set(r) not in used]
        i = rng.choice(cands)
        used.add(word_set(rows[i]))
        demos.append(i)

    pool = [i for i, r in enumerate(rows) if word_set(r) not in used]

    def public(r: dict) -> dict:
        return {k: v for k, v in r.items() if not k.startswith("_") and k != "category"}

    # ---- hidden test -------------------------------------------------------
    test_idx = list(picked["test"])
    rng.shuffle(test_idx)
    test_labels, test_inputs = [], []
    for n, i in enumerate(test_idx):
        r = rows[i]
        tid = f"test-{n:04d}"
        test_labels.append({
            "id": tid,
            "validity": bool(r["validity"]),
            "plausibility": bool(r["plausibility"]),
            "schema": r["schema"],
            "category": r["category"],
        })
        test_inputs.append({
            "id": tid,
            "premise1": r["premise1"],
            "premise2": r["premise2"],
            "conclusion": r["conclusion"],
        })

    dev_idx = list(picked["dev"])
    rng.shuffle(dev_idx)
    dev_rows = []
    for n, i in enumerate(dev_idx):
        r = rows[i]
        dev_rows.append({"id": f"dev-{n:04d}", **public(r), "category": r["category"],
                         "plausibility": bool(r["plausibility"]), "validity": bool(r["validity"])})

    demo_rows = [{**public(rows[i]), "category": rows[i]["category"]} for i in demos]

    (DATA / "splits").mkdir(parents=True, exist_ok=True)
    (DATA / "syllogistic_reasoning").mkdir(parents=True, exist_ok=True)

    def write_jsonl(path: Path, items: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=True) + "\n")

    write_jsonl(LABELS_OUT, test_labels)
    write_jsonl(DATA / "splits" / "test_inputs.jsonl", test_inputs)
    write_jsonl(DATA / "splits" / "dev.jsonl", dev_rows)
    write_jsonl(DATA / "splits" / "fewshot_demos.jsonl", demo_rows)

    pool_by_cat: dict[str, list[dict]] = defaultdict(list)
    for i in sorted(pool, key=lambda i: rows[i]["_src"]):
        pool_by_cat[rows[i]["category"]].append(public(rows[i]))
    for category, fname in FILES.items():
        with (DATA / "syllogistic_reasoning" / fname).open("w", encoding="utf-8") as fh:
            json.dump(pool_by_cat[category], fh, indent=1)

    def counts(idxs):
        c = defaultdict(int)
        for i in idxs:
            c[rows[i]["category"]] += 1
        return dict(sorted(c.items()))

    info = {
        "seed": SEED,
        "grouping": "word sets (unordered three terms) are assigned to at most one of test/dev/demos; "
                    "within a split at most one row per (word set, schema) and per sentence set; "
                    "the visible pool keeps only untouched word sets",
        "test_rows": counts(test_idx),
        "dev_rows": counts(dev_idx),
        "pool_rows": counts(pool),
        "dropped_rows": len(rows) - len(test_idx) - len(dev_idx) - len(pool) - len(demos),
        "per_schema_quota": {("plausible" if p else "implausible"): quota[p] for p in (True, False)},
    }
    with (DATA / "splits" / "split_info.json").open("w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
