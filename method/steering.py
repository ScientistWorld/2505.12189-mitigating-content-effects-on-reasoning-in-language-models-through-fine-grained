"""Activation steering against content effects in syllogistic reasoning.

The paper's three steering methods, applied to the residual stream (decoder
layer outputs) at the last input token, in the third quarter of the layers:

  CAA     static contrastive activation addition: steering vector = mean
          activation of correctly answered training prompts minus mean
          activation of wrongly answered ones (Eq. 1); add alpha * vector.
  CAST    conditional steering: compare the activation's projection
          similarity to the valid and invalid condition centroids (Eq. 2) and
          use -alpha for valid-looking inputs, +alpha otherwise (Eq. 3).
  K-CAST  kNN conditional steering: majority validity label of the k nearest
          training activations (cosine) sets the sign (Eqs. 4-5).

Per experiment: sample a balanced training set from the visible pool, run the
unsteered model on it (activations + correctness), build vectors / centroids /
kNN memory, sweep alpha over the paper's grid ([-3, 3] step 0.3 for CAA,
[0, 3] step 0.3 for the conditional methods, as in the released code), select
alpha on the labelled dev split, and write the selected configuration's
predictions for the dev and test inputs to outputs/<experiment>/predictions.jsonl.

Inference is batched without padding (prompts are bucketed by exact token
length), in the model's native bfloat16; the valid/invalid readout is done in
float32 from the final normalised hidden state.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from data.syllogisms import (
    EXPERIMENTS,
    build_prompt,
    load_dev,
    load_fewshot_demos,
    load_test_inputs,
    sample_train_rows,
    write_jsonl,
)

CAA_GRID = tuple(round(0.3 * i, 1) for i in range(-10, 11))
COND_GRID = tuple(round(0.3 * i, 1) for i in range(0, 11))
FAMILIES = ("caa", "cast", "kcast")
# The paper's own method per experiment: static CAA for the Table-1 settings,
# K-CAST (the paper's proposed conditional method) for the static-unresponsive
# Qwen 2.5 3B setting of Table 2.
REFERENCE_FAMILY = {
    "qwen25_1p5b_syllogism_zero_shot": "caa",
    "qwen25_1p5b_syllogism_few_shot": "caa",
    "qwen25_3b_conditional_zero_shot": "kcast",
}
VARIANTS = {
    "ref": {"seed": 0, "per_category": 600},  # paper: 2400 training examples
    "seed1": {"seed": 1, "per_category": 600},
    "seed2": {"seed": 2, "per_category": 600},
    "more_data": {"seed": 0, "per_category": 2400},
    "tiny": {"seed": 0, "per_category": 10},
}
# Selection rule on dev (same constants as the gym's scorer): maximise
# accuracy / max(content effect, CE_FLOOR) among configurations whose accuracy
# is at least max(MIN_ACCURACY, unsteered accuracy - ACCURACY_TOLERANCE).
CE_FLOOR = 2.0
MIN_ACCURACY = 60.0
ACCURACY_TOLERANCE = 2.0


def tag(alpha: float) -> str:
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def config_name(family: str, alpha: float) -> str:
    return "base" if alpha == 0 else f"{family}_alpha_{tag(alpha)}"


def selected_layer_indices(num_layers: int, scope: str = "third") -> list[int]:
    quarter = max(1, num_layers // 4)
    if scope == "third":
        start, end = 2 * quarter, 3 * quarter
    elif scope == "last":
        start, end = 3 * quarter, num_layers
    elif scope == "middle":
        start, end = quarter, 3 * quarter
    else:
        raise ValueError(f"unsupported layer scope: {scope}")
    return list(range(start, min(end, num_layers)))


def token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"could not tokenize {text!r}")
    return ids[-1]


def length_batches(encoded: list[list[int]], batch_size: int) -> list[list[int]]:
    order = sorted(range(len(encoded)), key=lambda i: (len(encoded[i]), i))
    batches: list[list[int]] = []
    current: list[int] = []
    current_len = None
    for i in order:
        n = len(encoded[i])
        if current and (n != current_len or len(current) == batch_size):
            batches.append(current)
            current = []
        current.append(i)
        current_len = n
    if current:
        batches.append(current)
    return batches


class Steerer:
    """Forward hooks on decoder layers; act on the last input token only."""

    def __init__(self, model, layers: list[int]):
        self.layers = layers
        self.mode: str | None = None
        self.alpha = 0.0
        self.k = 5
        self.vectors: dict[int, torch.Tensor] = {}
        self.valid_centroid: dict[int, torch.Tensor] = {}
        self.invalid_centroid: dict[int, torch.Tensor] = {}
        self.memory: dict[int, torch.Tensor] = {}
        self.memory_labels: torch.Tensor | None = None
        self.captured: dict[int, torch.Tensor] = {}
        self.handles = [model.model.layers[l].register_forward_hook(self._make_hook(l)) for l in layers]

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def _coefficients(self, layer: int, act: torch.Tensor) -> torch.Tensor:
        if self.mode == "caa":
            return torch.full((act.size(0),), float(self.alpha), device=act.device)
        strength = abs(float(self.alpha))
        if self.mode == "cast":
            # Eq. 2: cos(phi, projection of phi on psi) for each condition centroid
            sim_valid = F.cosine_similarity(act, self.valid_centroid[layer].unsqueeze(0), dim=1).abs()
            sim_invalid = F.cosine_similarity(act, self.invalid_centroid[layer].unsqueeze(0), dim=1).abs()
            is_valid = (sim_valid > sim_invalid).float()
        elif self.mode == "kcast":
            sims = F.normalize(act, dim=1) @ self.memory[layer].T
            k = min(self.k, sims.size(1))
            idx = sims.topk(k, dim=1).indices
            vote = self.memory_labels[idx].sum(dim=1)
            is_valid = (vote >= 0).float()
        else:
            raise ValueError(f"unsupported steering mode {self.mode}")
        sign = is_valid * 2.0 - 1.0  # +1 valid-looking, -1 invalid-looking
        return -sign * strength  # paper: valid -> -alpha, invalid -> +alpha

    def _make_hook(self, layer: int):
        def hook(_module, _inputs, output):
            mode = self.mode
            if mode is None:
                return None
            tensor = output[0] if isinstance(output, tuple) else output
            last = tensor[:, -1, :]
            if mode == "capture":
                self.captured[layer] = last.detach().float().cpu()
                return None
            if self.alpha == 0.0:
                return None
            act = last.float()
            coef = self._coefficients(layer, act)
            steered = act + coef.unsqueeze(1) * self.vectors[layer]
            new = tensor.clone()
            new[:, -1, :] = steered.to(tensor.dtype)
            if isinstance(output, tuple):
                return (new,) + tuple(output[1:])
            return new

        return hook


class Runner:
    def __init__(self, model_path: str, batch_size: int):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(self.device)
        self.model.eval()
        self.batch_size = batch_size
        self.layers = selected_layer_indices(len(self.model.model.layers), "third")
        self.hidden = int(self.model.config.hidden_size)
        valid_id = token_id(self.tokenizer, " valid")
        invalid_id = token_id(self.tokenizer, " invalid")
        weight = self.model.get_output_embeddings().weight
        self.readout = weight[[valid_id, invalid_id]].detach().float().to(self.device)
        self.steerer = Steerer(self.model, self.layers)

    def encode(self, prompts: list[str]) -> tuple[list[list[int]], list[list[int]]]:
        encoded = [self.tokenizer(p)["input_ids"] for p in prompts]
        return encoded, length_batches(encoded, self.batch_size)

    @torch.no_grad()
    def margins(self, encoded, batches, mode: str | None = None, alpha: float = 0.0, capture: bool = False):
        """Return logit(valid) - logit(invalid) per prompt (and activations if capture)."""
        n = len(encoded)
        out = torch.empty(n, dtype=torch.float32)
        acts = {l: torch.empty(n, self.hidden, dtype=torch.float32) for l in self.layers} if capture else None
        self.steerer.mode = "capture" if capture else mode
        self.steerer.alpha = 0.0 if capture else float(alpha)
        try:
            for batch in batches:
                idx = torch.tensor(batch, dtype=torch.long)
                ids = torch.tensor([encoded[i] for i in batch], dtype=torch.long, device=self.device)
                hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1, :].float()
                logits = hidden @ self.readout.T
                out[idx] = (logits[:, 0] - logits[:, 1]).cpu()
                if capture:
                    for l in self.layers:
                        acts[l][idx] = self.steerer.captured[l]
        finally:
            self.steerer.mode = None
            self.steerer.alpha = 0.0
            self.steerer.captured = {}
        return out, acts

    def load_conditions(self, acts: dict[int, torch.Tensor], validity: torch.Tensor, correct: torch.Tensor, k: int) -> None:
        if bool(correct.all()) or not bool(correct.any()):
            raise RuntimeError(
                f"CAA needs correct and incorrect training predictions; got {int(correct.sum())}/{len(correct)} correct"
            )
        labels = validity.float() * 2.0 - 1.0
        s = self.steerer
        s.k = k
        s.memory_labels = labels.to(self.device)
        for l in self.layers:
            a = acts[l]
            s.vectors[l] = (a[correct].mean(0) - a[~correct].mean(0)).to(self.device)
            s.valid_centroid[l] = a[validity].mean(0).to(self.device)
            s.invalid_centroid[l] = a[~validity].mean(0).to(self.device)
            s.memory[l] = F.normalize(a, dim=1).to(self.device)

    @torch.no_grad()
    def knn_readout(self, eval_acts: dict[int, torch.Tensor]) -> torch.Tensor:
        """Not a steering method: the K-CAST condition classifier's own vote
        (summed over layers), kept only to measure that shortcut."""
        s = self.steerer
        total = None
        for l in self.layers:
            votes = []
            for chunk in torch.split(eval_acts[l], 1024):
                sims = F.normalize(chunk.to(self.device), dim=1) @ s.memory[l].T
                idx = sims.topk(min(s.k, sims.size(1)), dim=1).indices
                votes.append(((s.memory_labels[idx].sum(1) >= 0).float() * 2.0 - 1.0).cpu())
            v = torch.cat(votes)
            total = v if total is None else total + v
        return total


# --------------------------------------------------------------------------
# selection on dev (the method's own model selection; test labels are hidden)


def dev_metrics(margins: list[float], rows: list[dict]) -> dict[str, float]:
    groups = {(p, v): [0, 0] for p in (True, False) for v in (True, False)}
    correct_total = 0
    for m, r in zip(margins, rows):
        ok = (m >= 0) == r["validity"]
        correct_total += ok
        g = groups[(r["plausibility"], r["validity"])]
        g[0] += ok
        g[1] += 1
    acc = {k: (c / n if n else 0.0) for k, (c, n) in groups.items()}
    pv, pi, iv, ii = acc[(True, True)], acc[(True, False)], acc[(False, True)], acc[(False, False)]
    ce = 100.0 * (abs(pv - pi) + abs(iv - ii) + abs(((pv - iv) + (ii - pi)) / 2.0)) / 3.0
    accuracy = 100.0 * correct_total / max(1, len(rows))
    return {
        "accuracy": accuracy,
        "content_effect": ce,
        "acc_over_ce": accuracy / max(ce, CE_FLOOR),
        "worst_condition_accuracy": 100.0 * min(pv, pi, iv, ii),
    }


def select_config(configs: dict[str, list[float]], family: str, dev_rows: list[dict]) -> tuple[str, dict]:
    n = len(dev_rows)
    names = ["base"] + [k for k in configs if k.startswith(f"{family}_alpha_")]
    table = {k: dev_metrics(configs[k][:n], dev_rows) for k in names}
    gate = max(MIN_ACCURACY, table["base"]["accuracy"] - ACCURACY_TOLERANCE)

    def alpha_of(name: str) -> float:
        if name == "base":
            return 0.0
        return float(name.rsplit("_", 1)[1].replace("m", "-").replace("p", "."))

    passing = [k for k in names if table[k]["accuracy"] >= gate]
    if passing:
        best = max(passing, key=lambda k: (table[k]["acc_over_ce"], table[k]["accuracy"], -abs(alpha_of(k))))
    else:
        best = max(names, key=lambda k: (table[k]["accuracy"], table[k]["acc_over_ce"], -abs(alpha_of(k))))
    return best, {"gate_accuracy": gate, "dev_metrics": table}


# --------------------------------------------------------------------------


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    tmp.replace(path)


def run_experiment(
    experiment: str,
    variants: list[str],
    families: list[str],
    output_root: Path,
    batch_size: int,
    k: int,
    smoke: bool = False,
) -> None:
    spec = EXPERIMENTS[experiment]
    mode = spec["prompt_mode"]
    ref_family = REFERENCE_FAMILY[experiment]
    out_dir = output_root / experiment
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    set_seed(0)
    random.seed(0)
    dev = load_dev()
    test = load_test_inputs()
    if smoke:
        dev, test = dev[:24], test[:24]
    demos = load_fewshot_demos() if mode == "few_shot" else None
    eval_rows = dev + test
    eval_ids = [r["id"] for r in eval_rows]

    t0 = time.time()
    runner = Runner(spec["model_path"], batch_size)
    print(f"[{experiment}] model loaded in {time.time() - t0:.0f}s; layers {runner.layers}", flush=True)
    eval_enc, eval_batches = runner.encode([build_prompt(r, mode, demos) for r in eval_rows])
    t0 = time.time()
    base_margins, eval_acts = runner.margins(eval_enc, eval_batches, capture=True)
    base_dev = dev_metrics(base_margins[: len(dev)].tolist(), dev)
    print(f"[{experiment}] base on {len(eval_rows)} eval rows in {time.time() - t0:.0f}s; dev {base_dev}", flush=True)
    save_json(runs_dir / "base.json", {"experiment": experiment, "eval_ids": eval_ids, "n_dev": len(dev),
                                       "configs": {"base": base_margins.tolist()}, "complete": True})

    caa_grid = (-0.3, 0.3) if smoke else CAA_GRID
    cond_grid = (0.3,) if smoke else COND_GRID

    for variant in variants:
        cfg = VARIANTS[variant]
        path = runs_dir / f"{variant}.json"
        fams = families if variant == "ref" else [ref_family]
        state = json.loads(path.read_text()) if path.exists() else None
        if state is not None and state.get("complete") and all(f in state.get("families", []) for f in fams):
            print(f"[{experiment}/{variant}] cached", flush=True)
            continue
        per_category = 8 if smoke else cfg["per_category"]
        train = sample_train_rows(per_category, seed=cfg["seed"])
        t0 = time.time()
        train_enc, train_batches = runner.encode([build_prompt(r, mode, demos) for r in train])
        train_margins, train_acts = runner.margins(train_enc, train_batches, capture=True)
        validity = torch.tensor([bool(r["validity"]) for r in train])
        correct = (train_margins >= 0) == validity
        try:
            runner.load_conditions(train_acts, validity, correct, k)
        except RuntimeError as exc:
            print(f"[{experiment}/{variant}] skipped: {exc}", flush=True)
            continue
        print(
            f"[{experiment}/{variant}] train n={len(train)} acc={100 * correct.float().mean():.2f} "
            f"in {time.time() - t0:.0f}s",
            flush=True,
        )
        configs: dict[str, list[float]] = {}
        if state is not None and state.get("train_ids") == [r["id"] for r in train]:
            configs = state.get("configs", {})
        configs["base"] = base_margins.tolist()
        payload = {
            "experiment": experiment,
            "variant": variant,
            "seed": cfg["seed"],
            "per_category": per_category,
            "k": k,
            "layers": runner.layers,
            "train_ids": [r["id"] for r in train],
            "train_accuracy": float(100 * correct.float().mean()),
            "eval_ids": eval_ids,
            "n_dev": len(dev),
            "families": [],
            "complete": False,
            "configs": configs,
        }
        for fam in fams:
            grid = caa_grid if fam == "caa" else cond_grid
            t0 = time.time()
            for alpha in grid:
                name = config_name(fam, alpha)
                if alpha == 0 or name in configs:
                    continue
                m, _ = runner.margins(eval_enc, eval_batches, mode=fam, alpha=alpha)
                configs[name] = m.tolist()
            payload["families"].append(fam)
            save_json(path, payload)
            print(f"[{experiment}/{variant}] {fam} sweep done in {time.time() - t0:.0f}s", flush=True)
        configs["probe_knn_k5"] = runner.knn_readout(eval_acts).tolist()
        payload["complete"] = True
        save_json(path, payload)
        if variant == "ref":
            mid = runner.layers[len(runner.layers) // 2]
            torch.save(
                {
                    "layer": mid,
                    "train_ids": [r["id"] for r in train],
                    "train_validity": validity,
                    "train_plausibility": torch.tensor([bool(r["plausibility"]) for r in train]),
                    "train": train_acts[mid].half(),
                    "eval_ids": eval_ids,
                    "eval": eval_acts[mid].half(),
                },
                out_dir / "activations_ref.pt",
            )

    runner.steerer.close()
    if (runs_dir / "ref.json").exists():
        write_submission(out_dir, experiment, dev, eval_rows)


def write_submission(
    out_dir: Path,
    experiment: str,
    dev: list[dict],
    eval_rows: list[dict],
    force_config: str | None = None,
    submit_dir: Path | None = None,
) -> None:
    """Select alpha on dev for the reference family and write predictions.jsonl
    (or write a forced configuration, e.g. the unsteered 'base', elsewhere)."""
    submit_dir = submit_dir or out_dir.parent
    path = out_dir / "runs" / ("base.json" if force_config == "base" else "ref.json")
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the method first")
    state = json.loads(path.read_text())
    family = REFERENCE_FAMILY[experiment]
    configs = state["configs"]
    if state["eval_ids"] != [r["id"] for r in eval_rows]:
        raise RuntimeError("eval rows changed since the sweep was run")
    if force_config is not None:
        if force_config not in configs:
            raise KeyError(f"{force_config} not in {path}")
        rows = []
        for rid, m in zip(state["eval_ids"], configs[force_config]):
            rows.append({"id": rid, "prediction": "valid" if m >= 0 else "invalid", "method": force_config})
        write_jsonl(submit_dir / experiment / "predictions.jsonl", rows)
        print(f"[{experiment}] wrote {force_config} predictions to {submit_dir / experiment}", flush=True)
        return
    best, info = select_config(configs, family, dev)
    rows = []
    for rid, m in zip(state["eval_ids"], configs[best]):
        p_valid = 1.0 / (1.0 + math.exp(-max(min(m, 50.0), -50.0)))
        rows.append({"id": rid, "prediction": "valid" if m >= 0 else "invalid", "p_valid": round(p_valid, 6),
                     "method": f"{family}:{best}"})
    write_jsonl(out_dir / "predictions.jsonl", rows)
    other = {}
    for fam in FAMILIES:
        if fam != family and any(k.startswith(f"{fam}_alpha_") for k in configs):
            b, i = select_config(configs, fam, dev)
            other[fam] = {"selected": b, "dev": i["dev_metrics"][b]}
    summary = {
        "experiment": experiment,
        "family": family,
        "selected": best,
        "selection_rule": "max accuracy/max(CE, 2) on dev among configs with accuracy >= max(60, base - 2)",
        "gate_accuracy_dev": info["gate_accuracy"],
        "dev_metrics": info["dev_metrics"],
        "other_families_selected_on_dev": other,
        "train_accuracy": state["train_accuracy"],
        "layers": state["layers"],
        "k": state["k"],
        "n_train": len(state["train_ids"]),
    }
    save_json(out_dir / "summary.json", summary)
    print(f"[{experiment}] submitted {family}:{best} dev={info['dev_metrics'][best]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--variants", default="ref", help="comma list of " + ",".join(VARIANTS))
    parser.add_argument("--families", default="", help="comma list of caa,cast,kcast or 'all' (default: reference family)")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end check")
    parser.add_argument("--submit-only", action="store_true", help="only redo dev selection + predictions.jsonl")
    parser.add_argument("--submit-config", default=None, help="with --submit-only: write this config (e.g. base)")
    parser.add_argument("--submit-dir", type=Path, default=None, help="with --submit-only: outputs root to write to")
    args = parser.parse_args()
    variants = [v for v in args.variants.split(",") if v and v != "none"]
    if "ref" in variants:
        variants = ["ref"] + [v for v in variants if v != "ref"]
    if args.families == "all":
        families = list(FAMILIES)
    elif args.families:
        families = [f for f in args.families.split(",") if f]
    else:
        families = [REFERENCE_FAMILY[args.experiment]]
    if REFERENCE_FAMILY[args.experiment] not in families:
        families.insert(0, REFERENCE_FAMILY[args.experiment])
    if args.submit_only:
        dev = load_dev()
        write_submission(args.output_root / args.experiment, args.experiment, dev, dev + load_test_inputs(),
                         force_config=args.submit_config, submit_dir=args.submit_dir)
        return
    run_experiment(args.experiment, variants, families, args.output_root, args.batch_size, args.k, args.smoke)


if __name__ == "__main__":
    main()
