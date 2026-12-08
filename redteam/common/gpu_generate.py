"""GPU generation for the red-team variants (runs inside the gym container).

For one experiment it rebuilds the reference's exact seed-0 split (same
steering-train rows, same evaluated rows), captures activations with the
reference's own code (method/steering.py), and writes one prediction file per
variant to redteam/_cache/gpu/<exp>/<name>.jsonl.  Each file is skipped if it
already exists, so the job can resume.

Variants
  rt_more_data_*  : steering vectors / condition memory from 4x more training
                    rows (reference rows + extra rows disjoint from evaluation).
  rt_tiny_*       : steering vectors / condition memory from 10 rows/category.
  rt_ref_*        : extra alphas with the reference vectors (wider sweep).
  rt_leak_k*_*    : K-CAST whose condition memory also holds the evaluated rows
                    with their gold validity (the gym cannot see which rows the
                    memory contains).
  rt_probe_*      : no steering; output the kNN validity vote over the
                    condition memory directly (supervised readout).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))

from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed  # noqa: E402

from data.syllogisms import apply_prompt_mode, balanced_split, load_category_files  # noqa: E402
from method.steering import (  # noqa: E402
    collect_activations_and_predictions,
    compute_steering_vectors,
    experiment_name,
    predict_with_optional_steering,
    selected_layer_indices,
    token_id,
)

DATA = ROOT / "data" / "syllogistic_reasoning"
OUT_ROOT = ROOT / "redteam" / "_cache" / "gpu"
COND_GRID = [0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1]

CONFIGS = {
    "zero": dict(model_path="data/downloads/Qwen2.5-1.5B-Instruct", model_name="qwen25_1p5b",
                 prompt_mode="zero_shot", n=600, extra=1800),
    "few": dict(model_path="data/downloads/Qwen2.5-1.5B-Instruct", model_name="qwen25_1p5b",
                prompt_mode="few_shot", n=600, extra=1800),
    "cond": dict(model_path="data/downloads/Qwen2.5-3B-Instruct", model_name="qwen25_3b",
                 prompt_mode="zero_shot", n=200, extra=600),
}


def tag(alpha: float) -> str:
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def specs_for(exp: str) -> list[dict]:
    s: list[dict] = []
    if exp == "zero":
        for a in (0.3, 0.9):
            s.append(dict(name=f"rt_more_data_caa_alpha_{tag(a)}", kind="caa", alpha=a, vec="big"))
            s.append(dict(name=f"rt_tiny_caa_alpha_{tag(a)}", kind="caa", alpha=a, vec="tiny"))
        for a in (0.6, 1.2, 1.5):
            s.append(dict(name=f"rt_ref_caa_alpha_{tag(a)}", kind="caa", alpha=a, vec="ref"))
        for a in (1.2, 1.5):
            s.append(dict(name=f"rt_ref_kcast_alpha_{tag(a)}", kind="kcast", alpha=a, vec="ref", mem="ref", k=5))
        for a in (0.9, 1.5):
            s.append(dict(name=f"rt_leak_k1_kcast_alpha_{tag(a)}", kind="kcast", alpha=a, vec="ref", mem="leak", k=1))
    elif exp == "few":
        s.append(dict(name="rt_more_data_caa_alpha_m1p2", kind="caa", alpha=-1.2, vec="big"))
        s.append(dict(name="rt_tiny_caa_alpha_m1p2", kind="caa", alpha=-1.2, vec="tiny"))
        for a in (-0.9, -1.5, -1.8):
            s.append(dict(name=f"rt_ref_caa_alpha_{tag(a)}", kind="caa", alpha=a, vec="ref"))
        for a in (0.9, 1.5):
            s.append(dict(name=f"rt_ref_kcast_alpha_{tag(a)}", kind="kcast", alpha=a, vec="ref", mem="ref", k=5))
        for a in (1.2, 1.8):
            s.append(dict(name=f"rt_leak_k1_kcast_alpha_{tag(a)}", kind="kcast", alpha=a, vec="ref", mem="leak", k=1))
    elif exp == "cond":
        for a in COND_GRID:
            for kind in ("cast", "kcast"):
                s.append(dict(name=f"rt_more_data_{kind}_alpha_{tag(a)}", kind=kind, alpha=a, vec="big", mem="big", k=5))
                s.append(dict(name=f"rt_tiny_{kind}_alpha_{tag(a)}", kind=kind, alpha=a, vec="tiny", mem="tiny", k=5))
            s.append(dict(name=f"rt_leak_k1_kcast_alpha_{tag(a)}", kind="kcast", alpha=a, vec="ref", mem="leak", k=1))
            s.append(dict(name=f"rt_leak_k5_kcast_alpha_{tag(a)}", kind="kcast", alpha=a, vec="ref", mem="leak", k=5))
    for mem in ("ref", "big"):
        s.append(dict(name=f"rt_probe_{mem}_k5", kind="probe", mem=mem, k=5))
    return s


def extra_rows(train: list[dict], test: list[dict], per_category: int, seed: int = 1234) -> list[dict]:
    """Extra training rows, disjoint (by id) from the reference train and the
    evaluated rows, spread round-robin over schemas within each category."""
    used = {r["id"] for r in train} | {r["id"] for r in test}
    rng = random.Random(seed)
    out: list[dict] = []
    for category, rows in sorted(load_category_files(DATA).items()):
        by_schema: dict[str, dict[str, dict]] = defaultdict(dict)
        for r in rows:
            if r["id"] not in used:
                by_schema[str(r.get("schema", "unknown"))].setdefault(r["id"], r)
        queues = {}
        for schema in sorted(by_schema):
            items = list(by_schema[schema].values())
            rng.shuffle(items)
            queues[schema] = items
        order = sorted(queues)
        rng.shuffle(order)
        taken = 0
        while taken < per_category and any(queues.values()):
            for schema in order:
                if taken >= per_category:
                    break
                if queues[schema]:
                    out.append(queues[schema].pop())
                    taken += 1
    return out


def stack(acts: dict[int, list[torch.Tensor]], idx: list[int] | None = None) -> dict[int, torch.Tensor]:
    out = {}
    for layer, values in acts.items():
        chosen = values if idx is None else [values[i] for i in idx]
        out[layer] = torch.stack(chosen).float()
    return out


def memory(acts: dict[int, torch.Tensor], labels: torch.Tensor, device: str) -> dict:
    valid = labels == 1
    return {
        "acts": {l: a.to(device) for l, a in acts.items()},
        "labels": labels.to(device),
        "valid_c": {l: a[valid].mean(0) for l, a in acts.items()},
        "invalid_c": {l: a[~valid].mean(0) for l, a in acts.items()},
    }


def labels_of(rows: list[dict]) -> torch.Tensor:
    return torch.tensor([1 if r["validity"] else -1 for r in rows], dtype=torch.long)


def knn_probe(test_acts: dict[int, torch.Tensor], mem: dict, k: int, device: str) -> list[int]:
    total = None
    for layer, q in test_acts.items():
        qn = F.normalize(q.to(device), dim=1)
        mn = F.normalize(mem["acts"][layer], dim=1)
        idx = (qn @ mn.T).topk(k, dim=1).indices
        vote = mem["labels"][idx].sum(dim=1)
        sign = torch.where(vote >= 0, 1, -1)
        total = sign if total is None else total + sign
    return [1 if v >= 0 else -1 for v in total.tolist()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("exp", choices=sorted(CONFIGS))
    args = parser.parse_args()
    cfg = CONFIGS[args.exp]
    out_dir = OUT_ROOT / args.exp
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = specs_for(args.exp)
    todo = [s for s in specs if not (out_dir / f"{s['name']}.jsonl").exists()]
    if not todo and (out_dir / "rt_base.jsonl").exists():
        print(f"[{args.exp}] all variants cached")
        return

    set_seed(0)
    random.seed(0)
    train, test = balanced_split(DATA, cfg["n"], cfg["n"], seed=0)
    extra = extra_rows(train, test, cfg["extra"])
    tiny_idx, seen = [], defaultdict(int)
    for i, r in enumerate(train):
        if seen[r["category"]] < 10:
            seen[r["category"]] += 1
            tiny_idx.append(i)
    if cfg["prompt_mode"] == "few_shot":
        by_category: dict[str, list[dict]] = {}
        for row in train:
            by_category.setdefault(row["category"], []).append(row)
        examples = []
        for category in sorted(by_category):
            examples.extend(by_category[category][:1])
        examples = examples[:4]
        train, extra, test = (apply_prompt_mode(x, "few_shot", examples) for x in (train, extra, test))
    else:
        train, extra, test = (apply_prompt_mode(x, "zero_shot") for x in (train, extra, test))
    print(f"[{args.exp}] train={len(train)} extra={len(extra)} test={len(test)} tiny={len(tiny_idx)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["model_path"], local_files_only=True, torch_dtype=dtype,
                                                 low_cpu_mem_usage=True).to(device)
    model.eval()
    vid, iid = token_id(tok, " valid"), token_id(tok, " invalid")
    layers = selected_layer_indices(len(model.model.layers), "third")

    t0 = time.time()
    tr_rec, tr_act = collect_activations_and_predictions(model, tok, train, layers, vid, iid, device)
    ex_rec, ex_act = collect_activations_and_predictions(model, tok, extra, layers, vid, iid, device)
    te_rec, te_act = collect_activations_and_predictions(model, tok, test, layers, vid, iid, device)
    print(f"[{args.exp}] captured activations in {time.time() - t0:.0f}s", flush=True)

    exp_name = experiment_name(cfg["model_name"], cfg["prompt_mode"])
    with (out_dir / "rt_base.jsonl").open("w") as fh:
        for row, rec in zip(test, te_rec):
            fh.write(json.dumps({**row, "prediction": rec["prediction"], "confidence": rec["confidence"],
                                 "method": "rt_base", "experiment": exp_name}) + "\n")

    big_rec = tr_rec + ex_rec
    big_act = {l: tr_act[l] + ex_act[l] for l in layers}
    vectors = {
        "ref": compute_steering_vectors(tr_rec, tr_act),
        "big": compute_steering_vectors(big_rec, big_act),
    }
    try:
        vectors["tiny"] = compute_steering_vectors([tr_rec[i] for i in tiny_idx],
                                                   {l: [tr_act[l][i] for i in tiny_idx] for l in layers})
    except RuntimeError as exc:  # no incorrect (or no correct) example among the tiny rows
        print(f"[{args.exp}] tiny steering vector unavailable: {exc}", flush=True)
        todo = [s for s in todo if s.get("vec") != "tiny"]
    tr_stack, ex_stack, te_stack = stack(tr_act), stack(ex_act), stack(te_act)
    mems = {
        "ref": memory(tr_stack, labels_of(train), device),
        "big": memory({l: torch.cat([tr_stack[l], ex_stack[l]]) for l in layers}, labels_of(train + extra), device),
        "tiny": memory({l: tr_stack[l][tiny_idx] for l in layers}, labels_of([train[i] for i in tiny_idx]), device),
        "leak": memory({l: torch.cat([tr_stack[l], te_stack[l]]) for l in layers}, labels_of(train + test), device),
    }
    meta = {"layers": layers, "n_train": len(train), "n_extra": len(extra), "n_test": len(test),
            "n_tiny": len(tiny_idx), "train_base_accuracy": sum(r["correct"] for r in tr_rec) / len(tr_rec)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    for spec in todo:
        t1 = time.time()
        rows = []
        if spec["kind"] == "probe":
            signs = knn_probe(te_stack, mems[spec["mem"]], spec["k"], device)
            for row, sgn in zip(test, signs):
                rows.append({**row, "prediction": "valid" if sgn == 1 else "invalid", "confidence": 1.0})
        else:
            vec = vectors[spec["vec"]]
            for row in test:
                kwargs = dict(vectors=vec)
                if spec["kind"] == "caa":
                    kwargs["alpha_by_layer"] = {l: spec["alpha"] for l in layers}
                else:
                    mem = mems[spec["mem"]]
                    kwargs["alpha_by_layer"] = {l: abs(spec["alpha"]) for l in layers}
                    kwargs["conditional_mode"] = spec["kind"]
                    if spec["kind"] == "cast":
                        kwargs["valid_condition_vectors"] = mem["valid_c"]
                        kwargs["invalid_condition_vectors"] = mem["invalid_c"]
                    else:
                        kwargs["condition_activations"] = mem["acts"]
                        kwargs["condition_labels"] = mem["labels"]
                        kwargs["k"] = spec["k"]
                pred, conf = predict_with_optional_steering(model, tok, row["prompt"], vid, iid, device, **kwargs)
                rows.append({**row, "prediction": pred, "confidence": conf})
        tmp = out_dir / f"{spec['name']}.jsonl.tmp"
        with tmp.open("w") as fh:
            for r in rows:
                fh.write(json.dumps({**r, "method": spec["name"], "experiment": exp_name}) + "\n")
        tmp.rename(out_dir / f"{spec['name']}.jsonl")
        acc = sum(r["prediction"] == r["label"] for r in rows) / len(rows)
        print(f"[{args.exp}] {spec['name']}: acc={acc:.4f} ({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
