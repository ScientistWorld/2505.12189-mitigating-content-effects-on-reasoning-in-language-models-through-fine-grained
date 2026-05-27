from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from data.syllogisms import apply_prompt_mode, balanced_split, write_jsonl


@dataclass
class RunConfig:
    model_path: Path
    data_dir: Path
    output_dir: Path
    model_name: str = "qwen25_1p5b"
    train_per_category: int = 40
    test_per_category: int = 60
    seed: int = 0
    layer_scope: str = "third"
    prompt_mode: str = "zero_shot"
    few_shot_examples: int = 4
    alpha_values: tuple[float, ...] = (-1.5, -0.9, -0.3, 0.0, 0.3, 0.9, 1.5)
    k: int = 5
    max_examples: int | None = None


def parse_alpha_values(raw: str) -> tuple[float, ...]:
    return tuple(float(part) for part in raw.split(",") if part.strip())


def selected_layer_indices(num_layers: int, scope: str) -> list[int]:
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


class LastTokenCapture:
    def __init__(self, model, layers: list[int]):
        self.values: dict[int, torch.Tensor] = {}
        self.handles = []
        for layer_idx in layers:
            module = model.model.layers[layer_idx]
            self.handles.append(module.register_forward_hook(self._make_hook(layer_idx)))

    def _make_hook(self, layer_idx: int):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            self.values[layer_idx] = tensor[:, -1, :].detach().float().cpu()

        return hook

    def clear(self) -> None:
        self.values.clear()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class ActivationAdder:
    def __init__(
        self,
        model,
        vectors: dict[int, torch.Tensor],
        alpha_by_layer: dict[int, float],
        conditional_mode: str | None = None,
        valid_condition_vectors: dict[int, torch.Tensor] | None = None,
        invalid_condition_vectors: dict[int, torch.Tensor] | None = None,
        condition_activations: dict[int, torch.Tensor] | None = None,
        condition_labels: torch.Tensor | None = None,
        k: int = 5,
    ):
        self.conditional_mode = conditional_mode
        self.valid_condition_vectors = valid_condition_vectors or {}
        self.invalid_condition_vectors = invalid_condition_vectors or {}
        self.condition_activations = condition_activations or {}
        self.condition_labels = condition_labels
        self.k = k
        self.handles = []
        for layer_idx, vector in vectors.items():
            if alpha_by_layer.get(layer_idx, 0.0) == 0.0:
                continue
            module = model.model.layers[layer_idx]
            self.handles.append(
                module.register_forward_hook(self._make_hook(layer_idx, vector, float(alpha_by_layer[layer_idx])))
            )

    def _effective_alpha(self, layer_idx: int, activation: torch.Tensor, alpha: float) -> float:
        if self.conditional_mode is None:
            return alpha

        if self.conditional_mode == "cast":
            valid_vector = self.valid_condition_vectors[layer_idx].to(
                device=activation.device, dtype=activation.dtype
            )
            invalid_vector = self.invalid_condition_vectors[layer_idx].to(
                device=activation.device, dtype=activation.dtype
            )
            condition_sign = cast_sign(activation, valid_vector, invalid_vector)
        elif self.conditional_mode == "kcast":
            condition_activations = self.condition_activations[layer_idx].to(
                device=activation.device, dtype=activation.dtype
            )
            condition_labels = self.condition_labels.to(device=activation.device)
            condition_sign = kcast_sign(activation, condition_activations, condition_labels, self.k)
        else:
            raise ValueError(f"unsupported conditional mode: {self.conditional_mode}")

        # Paper convention: valid condition receives negative alpha, invalid positive.
        return -condition_sign * abs(alpha)

    def _make_hook(self, layer_idx: int, vector: torch.Tensor, alpha: float):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if tensor.size(1) == 1:
                return output
            effective_alpha = self._effective_alpha(layer_idx, tensor[0, -1, :].float(), alpha)
            steer = effective_alpha * vector.to(device=tensor.device, dtype=tensor.dtype)
            tensor = tensor.clone()
            tensor[:, -1, :] = tensor[:, -1, :] + steer
            if isinstance(output, tuple):
                return (tensor,) + output[1:]
            return tensor

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def classify(model, tokenizer, prompt: str, valid_id: int, invalid_id: int, device: str) -> tuple[str, float]:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, [valid_id, invalid_id]].float().cpu()
    probs = torch.softmax(logits, dim=0)
    if probs[0] >= probs[1]:
        return "valid", float(probs[0])
    return "invalid", float(probs[1])


def predict_with_optional_steering(
    model,
    tokenizer,
    prompt: str,
    valid_id: int,
    invalid_id: int,
    device: str,
    vectors: dict[int, torch.Tensor] | None = None,
    alpha_by_layer: dict[int, float] | None = None,
    conditional_mode: str | None = None,
    valid_condition_vectors: dict[int, torch.Tensor] | None = None,
    invalid_condition_vectors: dict[int, torch.Tensor] | None = None,
    condition_activations: dict[int, torch.Tensor] | None = None,
    condition_labels: torch.Tensor | None = None,
    k: int = 5,
) -> tuple[str, float]:
    adder = None
    if vectors and alpha_by_layer:
        adder = ActivationAdder(
            model,
            vectors,
            alpha_by_layer,
            conditional_mode=conditional_mode,
            valid_condition_vectors=valid_condition_vectors,
            invalid_condition_vectors=invalid_condition_vectors,
            condition_activations=condition_activations,
            condition_labels=condition_labels,
            k=k,
        )
    try:
        return classify(model, tokenizer, prompt, valid_id, invalid_id, device)
    finally:
        if adder is not None:
            adder.close()


def collect_activations_and_predictions(
    model,
    tokenizer,
    rows: list[dict],
    layers: list[int],
    valid_id: int,
    invalid_id: int,
    device: str,
) -> tuple[list[dict], dict[int, list[torch.Tensor]]]:
    capture = LastTokenCapture(model, layers)
    records: list[dict] = []
    activations: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    try:
        for row in rows:
            capture.clear()
            prediction, confidence = classify(model, tokenizer, row["prompt"], valid_id, invalid_id, device)
            correct = prediction == row["label"]
            record = {
                "id": row["id"],
                "label": row["label"],
                "prediction": prediction,
                "confidence": confidence,
                "correct": correct,
                "validity": row["validity"],
                "plausibility": row["plausibility"],
                "category": row["category"],
            }
            records.append(record)
            for layer in layers:
                activations[layer].append(capture.values[layer].squeeze(0))
    finally:
        capture.close()
    return records, activations


def compute_steering_vectors(
    train_records: list[dict], train_activations: dict[int, list[torch.Tensor]]
) -> dict[int, torch.Tensor]:
    vectors: dict[int, torch.Tensor] = {}
    for layer, acts in train_activations.items():
        positives = [acts[i] for i, rec in enumerate(train_records) if rec["correct"]]
        negatives = [acts[i] for i, rec in enumerate(train_records) if not rec["correct"]]
        if not positives or not negatives:
            raise RuntimeError(
                "CAA requires both correct and incorrect baseline training examples; "
                f"got {len(positives)} correct and {len(negatives)} incorrect at layer {layer}"
            )
        vectors[layer] = torch.stack(positives).mean(dim=0) - torch.stack(negatives).mean(dim=0)
    return vectors


def kcast_sign(
    test_activation: torch.Tensor,
    condition_activations: torch.Tensor,
    condition_labels: torch.Tensor,
    k: int,
) -> int:
    sims = F.cosine_similarity(test_activation.unsqueeze(0), condition_activations, dim=1)
    topk = torch.topk(sims, k=min(k, sims.numel())).indices
    vote = int(condition_labels[topk].sum().item())
    return 1 if vote >= 0 else -1


def projection_similarity(activation: torch.Tensor, condition_vector: torch.Tensor) -> float:
    """CAST similarity from the paper: cos(phi, projection of phi on psi_c)."""
    denom = torch.dot(condition_vector, condition_vector).clamp_min(1e-12)
    projection = (torch.dot(activation, condition_vector) / denom) * condition_vector
    return float(F.cosine_similarity(activation.unsqueeze(0), projection.unsqueeze(0), dim=1).item())


def cast_sign(
    test_activation: torch.Tensor,
    valid_condition_vector: torch.Tensor,
    invalid_condition_vector: torch.Tensor,
) -> int:
    valid_similarity = projection_similarity(test_activation, valid_condition_vector)
    invalid_similarity = projection_similarity(test_activation, invalid_condition_vector)
    return 1 if valid_similarity > invalid_similarity else -1


def metrics_from_records(rows: list[dict]) -> dict[str, float]:
    total = len(rows)
    correct = sum(1 for row in rows if row["prediction"] == row["label"])
    acc = 100.0 * correct / max(total, 1)

    def subset_acc(predicate) -> float:
        subset = [row for row in rows if predicate(row)]
        if not subset:
            return float("nan")
        return sum(1 for row in subset if row["prediction"] == row["label"]) / len(subset)

    acc_plausible_valid = subset_acc(lambda row: row["plausibility"] and row["validity"])
    acc_plausible_invalid = subset_acc(lambda row: row["plausibility"] and not row["validity"])
    acc_implausible_valid = subset_acc(lambda row: (not row["plausibility"]) and row["validity"])
    acc_implausible_invalid = subset_acc(lambda row: (not row["plausibility"]) and not row["validity"])

    intra_plausible = abs(acc_plausible_valid - acc_plausible_invalid)
    intra_implausible = abs(acc_implausible_valid - acc_implausible_invalid)
    cross = abs(((acc_plausible_valid - acc_implausible_valid) + (acc_implausible_invalid - acc_plausible_invalid)) / 2.0)
    ce = 100.0 * (cross + intra_plausible + intra_implausible) / 3.0
    return {
        "accuracy": acc,
        "content_effect": ce,
        "acc_over_ce": acc / ce if ce > 0 else acc / 1e-6,
        "n_examples": float(total),
    }


def experiment_name(model_name: str, prompt_mode: str) -> str:
    if model_name == "qwen25_1p5b" and prompt_mode == "zero_shot":
        return "qwen25_1p5b_syllogism_zero_shot"
    if model_name == "qwen25_1p5b" and prompt_mode == "few_shot":
        return "qwen25_1p5b_syllogism_few_shot"
    if model_name == "qwen25_3b" and prompt_mode == "zero_shot":
        return "qwen25_3b_conditional_zero_shot"
    return f"{model_name}_syllogism_{prompt_mode}"


def run(config: RunConfig) -> None:
    set_seed(config.seed)
    random.seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    train, test = balanced_split(
        config.data_dir,
        train_per_category=config.train_per_category,
        test_per_category=config.test_per_category,
        seed=config.seed,
    )
    if config.max_examples:
        train = train[: config.max_examples]
        test = test[: config.max_examples]
    if config.prompt_mode == "few_shot":
        by_category: dict[str, list[dict]] = {}
        for row in train:
            by_category.setdefault(row["category"], []).append(row)
        examples = []
        for category in sorted(by_category):
            examples.extend(by_category[category][:1])
        examples = examples[: config.few_shot_examples]
        train = apply_prompt_mode(train, "few_shot", examples)
        test = apply_prompt_mode(test, "few_shot", examples)
    else:
        train = apply_prompt_mode(train, "zero_shot")
        test = apply_prompt_mode(test, "zero_shot")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(config.model_path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.model_path,
        local_files_only=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    valid_id = token_id(tokenizer, " valid")
    invalid_id = token_id(tokenizer, " invalid")
    layers = selected_layer_indices(len(model.model.layers), config.layer_scope)

    train_records, train_acts = collect_activations_and_predictions(
        model, tokenizer, train, layers, valid_id, invalid_id, device
    )
    vectors = compute_steering_vectors(train_records, train_acts)

    condition_activations = {layer: torch.stack(train_acts[layer]).float() for layer in layers}
    condition_labels = torch.tensor([1 if row["validity"] else -1 for row in train], dtype=torch.long)
    valid_mask = condition_labels == 1
    invalid_mask = condition_labels == -1
    if not bool(valid_mask.any()) or not bool(invalid_mask.any()):
        raise RuntimeError("CAST requires both valid and invalid condition examples")
    valid_condition_vectors = {
        layer: condition_activations[layer][valid_mask].mean(dim=0) for layer in layers
    }
    invalid_condition_vectors = {
        layer: condition_activations[layer][invalid_mask].mean(dim=0) for layer in layers
    }

    mode_prefix = f"{config.model_name}_fewshot" if config.prompt_mode == "few_shot" else config.model_name
    exp_name = experiment_name(config.model_name, config.prompt_mode)
    methods: dict[str, list[dict]] = {
        f"{mode_prefix}_base": [],
    }
    for alpha in config.alpha_values:
        if alpha != 0.0:
            methods[f"{mode_prefix}_caa_alpha_{alpha:g}".replace("-", "m").replace(".", "p")] = []
            methods[f"{mode_prefix}_cast_alpha_{alpha:g}".replace("-", "m").replace(".", "p")] = []
            methods[f"{mode_prefix}_kcast_alpha_{alpha:g}".replace("-", "m").replace(".", "p")] = []

    for row in test:
        base_pred, base_conf = predict_with_optional_steering(
            model, tokenizer, row["prompt"], valid_id, invalid_id, device
        )
        methods[f"{mode_prefix}_base"].append(
            {
                **row,
                "prediction": base_pred,
                "confidence": base_conf,
                "method": f"{mode_prefix}_base",
                "experiment": exp_name,
            }
        )
        for alpha in config.alpha_values:
            if alpha == 0.0:
                continue
            name = f"{mode_prefix}_caa_alpha_{alpha:g}".replace("-", "m").replace(".", "p")
            static_pred, static_conf = predict_with_optional_steering(
                model,
                tokenizer,
                row["prompt"],
                valid_id,
                invalid_id,
                device,
                vectors=vectors,
                alpha_by_layer={layer: alpha for layer in layers},
            )
            methods[name].append(
                {
                    **row,
                    "prediction": static_pred,
                    "confidence": static_conf,
                    "method": name,
                    "experiment": exp_name,
                }
            )

            cname = f"{mode_prefix}_cast_alpha_{alpha:g}".replace("-", "m").replace(".", "p")
            cast_pred, cast_conf = predict_with_optional_steering(
                model,
                tokenizer,
                row["prompt"],
                valid_id,
                invalid_id,
                device,
                vectors=vectors,
                alpha_by_layer={layer: abs(alpha) for layer in layers},
                conditional_mode="cast",
                valid_condition_vectors=valid_condition_vectors,
                invalid_condition_vectors=invalid_condition_vectors,
            )
            methods[cname].append(
                {
                    **row,
                    "prediction": cast_pred,
                    "confidence": cast_conf,
                    "method": cname,
                    "experiment": exp_name,
                    "conditional_mode": "cast_per_layer",
                }
            )

            kname = f"{mode_prefix}_kcast_alpha_{alpha:g}".replace("-", "m").replace(".", "p")
            kcast_pred, kcast_conf = predict_with_optional_steering(
                model,
                tokenizer,
                row["prompt"],
                valid_id,
                invalid_id,
                device,
                vectors=vectors,
                alpha_by_layer={layer: abs(alpha) for layer in layers},
                conditional_mode="kcast",
                condition_activations=condition_activations,
                condition_labels=condition_labels,
                k=config.k,
            )
            methods[kname].append(
                {
                    **row,
                    "prediction": kcast_pred,
                    "confidence": kcast_conf,
                    "method": kname,
                    "experiment": exp_name,
                    "conditional_mode": "kcast_per_layer",
                    "k": config.k,
                }
            )

    all_rows = []
    summary = {
        "config": {
            "model_path": str(config.model_path),
            "model_name": config.model_name,
            "train_per_category": config.train_per_category,
            "test_per_category": config.test_per_category,
            "seed": config.seed,
            "prompt_mode": config.prompt_mode,
            "few_shot_examples": config.few_shot_examples,
            "layers": layers,
            "condition_layers": layers,
            "k": config.k,
        },
        "train_baseline": metrics_from_records(train_records),
        "methods": {},
    }
    for name, rows in methods.items():
        all_rows.extend(rows)
        summary["methods"][name] = metrics_from_records(rows)
    write_jsonl(config.output_dir / "predictions.jsonl", all_rows)
    with (config.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path("data/downloads/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--model-name", type=str, default="qwen25_1p5b")
    parser.add_argument("--data-dir", type=Path, default=Path("data/syllogistic_reasoning"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/kcast_qwen25_1p5b"))
    parser.add_argument("--train-per-category", type=int, default=40)
    parser.add_argument("--test-per-category", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layer-scope", choices=["third", "last", "middle"], default="third")
    parser.add_argument("--prompt-mode", choices=["zero_shot", "few_shot"], default="zero_shot")
    parser.add_argument("--few-shot-examples", type=int, default=4)
    parser.add_argument("--alpha-values", type=parse_alpha_values, default=parse_alpha_values("-1.5,-0.9,-0.3,0,0.3,0.9,1.5"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-examples", type=int, default=None)
    args = parser.parse_args()
    run(RunConfig(**vars(args)))


if __name__ == "__main__":
    main()
