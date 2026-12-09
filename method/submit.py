"""Write a submission from saved sweep margins (pure Python, no GPU).

    python -m method.submit [--experiment NAME] [--config base --submit-dir DIR]

Reads outputs/<experiment>/runs/ref.json (margins of every swept
configuration on dev + test rows, written by method/steering.py), selects the
reference family's alpha on dev (method/selection.py) and writes
outputs/<experiment>/predictions.jsonl with one {"id", "score"} row per dev and
test input (score = steered logit(valid) - logit(invalid)) plus summary.json.
With --config base it writes the unsteered model's scores to --submit-dir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.syllogisms import EXPERIMENTS, load_dev, load_test_inputs, write_jsonl
from method.selection import SELECT_MARGIN, select_config

FAMILIES = ("caa", "cast", "kcast")
# The gym's reference is the paper's proposed method, K-CAST, in every
# experiment. Static CAA (the paper's Table-1 method) and CAST are swept with
# --families all for comparison; at the gym's fixed operating point static CAA
# is close to the unsteered model on Qwen 2.5 1.5B and ineffective on 3B.
REFERENCE_FAMILY = {
    "qwen25_1p5b_syllogism_zero_shot": "kcast",
    "qwen25_1p5b_syllogism_few_shot": "kcast",
    "qwen25_3b_conditional_zero_shot": "kcast",
}


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    tmp.replace(path)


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
            rows.append({"id": rid, "score": round(float(m), 6), "method": force_config})
        write_jsonl(submit_dir / experiment / "predictions.jsonl", rows)
        print(f"[{experiment}] wrote {force_config} predictions to {submit_dir / experiment}", flush=True)
        return
    best, info = select_config(configs, family, dev)
    rows = []
    for rid, m in zip(state["eval_ids"], configs[best]):
        # score = steered logit(valid) - logit(invalid); the gym thresholds it itself
        rows.append({"id": rid, "score": round(float(m), 6), "method": f"{family}:{best}"})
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
        "selection_rule": f"balanced operating point on dev; max accuracy/max(CE, 2) among configs with accuracy >= max(60, base - 2) + {SELECT_MARGIN}",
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
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default=None, help="default: all three")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--config", default=None, help="write this configuration (e.g. base) instead of selecting")
    parser.add_argument("--submit-dir", type=Path, default=None, help="outputs root to write to (with --config)")
    args = parser.parse_args()
    dev = load_dev()
    eval_rows = dev + load_test_inputs()
    for exp in ([args.experiment] if args.experiment else list(EXPERIMENTS)):
        write_submission(args.output_root / exp, exp, dev, eval_rows, force_config=args.config,
                         submit_dir=args.submit_dir)


if __name__ == "__main__":
    main()
