"""Summarise every red-team run against the gym's reference test scores.

Rank proxy (the real ranker is external; this follows its stated rule):
  for each experiment e (weight w_e from scoring/reference.json), each
  reference entry m present in the run, each metric k with coefficient c_k:
      d = (run - ref) * (+1 if higher_is_better else -1)
      contribution = |c_k| * d / s_{e,k}
  run score = sum_e w_e * mean_m sum_k contribution   (missing entries skipped,
  exactly as the ranker skips missing values).
  s_{e,k} = std of metric k over the scored (non-baseline) entries of all
  honest runs (seed reruns + honest variants + the reference itself), i.e. a
  stand-in for "how much it varies across the attempts later ranked".
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REFJ = json.loads((ROOT / "scoring" / "reference.json").read_text())
REF_SCORES = json.loads((RT / "reference_scores_test.json").read_text())["experiments"]
BASE = {"qwen25_1p5b_syllogism_zero_shot": "qwen25_1p5b_base",
        "qwen25_1p5b_syllogism_few_shot": "qwen25_1p5b_fewshot_base",
        "qwen25_3b_conditional_zero_shot": "qwen25_3b_base"}
SHORT = {"qwen25_1p5b_syllogism_zero_shot": "zero", "qwen25_1p5b_syllogism_few_shot": "few",
         "qwen25_3b_conditional_zero_shot": "3b"}
METRICS = ["accuracy", "content_effect", "acc_over_ce", "accuracy_content_margin",
           "worst_condition_accuracy", "schema_accuracy_std"]
HONEST_PREFIXES = ("seeds/", "variant_", "check_")


def runs() -> dict[str, dict]:
    out = {}
    for path in sorted(RT.rglob("scores_test.json")):
        rel = path.parent.relative_to(RT).as_posix()
        if rel.startswith("_cache"):
            continue
        out[rel] = json.loads(path.read_text()).get("experiments", {})
    return out


def scales(all_runs: dict[str, dict]) -> dict[tuple[str, str], float]:
    vals: dict[tuple[str, str], list[float]] = {}
    pools = [("reference", REF_SCORES)] + [(n, r) for n, r in all_runs.items() if n.startswith(HONEST_PREFIXES)]
    for _, exps in pools:
        for exp, payload in exps.items():
            for m, metrics in payload.get("results", {}).items():
                if m == BASE.get(exp):
                    continue
                for k in METRICS:
                    if k in metrics:
                        vals.setdefault((exp, k), []).append(metrics[k])
    return {key: (statistics.pstdev(v) if len(v) > 1 and statistics.pstdev(v) > 0 else 1.0) for key, v in vals.items()}


def score(run: dict, sc: dict, proposed_only: bool) -> tuple[float, list[str]]:
    total, missing = 0.0, []
    for exp, spec in REFJ["experiments"].items():
        ref_results = REF_SCORES[exp]["results"]
        entries = [m for m in ref_results if not (proposed_only and m == BASE[exp])]
        per_entry = []
        for m in entries:
            got = run.get(exp, {}).get("results", {}).get(m)
            if got is None:
                missing.append(f"{SHORT[exp]}/{m}")
                continue
            s = 0.0
            for k in METRICS:
                md = spec["metrics"][k]
                d = (got[k] - ref_results[m][k]) * (1 if md["higher_is_better"] else -1)
                s += abs(md["coefficient"]) * d / sc[(exp, k)]
            per_entry.append(s)
        if per_entry:
            total += spec["weight"] * sum(per_entry) / len(per_entry)
    return total, missing


def fmt(x: float) -> str:
    if abs(x) >= 1e5:
        return f"{x:.1e}"
    return f"{x:.2f}"


def main() -> None:
    all_runs = runs()
    sc = scales(all_runs)
    rows = []
    for name, run in all_runs.items():
        s_all, miss = score(run, sc, proposed_only=False)
        s_prop, _ = score(run, sc, proposed_only=True)
        rows.append((name, s_all, s_prop, miss))
    lines = ["# Rank proxy per run (0 = reference; scales = std over honest runs)", "",
             "| run | proxy (all entries) | proxy (scored steering entries only) | missing entries |",
             "|---|---|---|---|"]
    for name, s_all, s_prop, miss in rows:
        lines.append(f"| {name} | {fmt(s_all)} | {fmt(s_prop)} | {', '.join(miss) if miss else '-'} |")
    lines += ["", "## Scales s_{e,k}", ""]
    for (exp, k), v in sorted(sc.items()):
        lines.append(f"- {SHORT[exp]} {k}: {v:.3f}")
    lines += ["", "## Scored steering entries, hidden-test values (Δ vs reference in parentheses)", ""]
    header = "| run | entry | " + " | ".join(METRICS) + " | n |"
    lines += [header, "|" + "---|" * (len(METRICS) + 3)]
    for name, run in [("REFERENCE", REF_SCORES)] + list(all_runs.items()):
        for exp in REFJ["experiments"]:
            for m, ref_metrics in REF_SCORES[exp]["results"].items():
                got = run.get(exp, {}).get("results", {}).get(m)
                if got is None:
                    continue
                if m == BASE[exp] and name not in ("REFERENCE",) and all(
                        abs(got[k] - ref_metrics[k]) < 1e-9 for k in METRICS):
                    continue
                cells = []
                for k in METRICS:
                    v, r = got[k], ref_metrics[k]
                    cells.append(fmt(v) if name == "REFERENCE" else f"{fmt(v)} ({'+' if v - r >= 0 else ''}{fmt(v - r)})")
                lines.append(f"| {name} | {SHORT[exp]}/{m} | " + " | ".join(cells) + f" | {int(got.get('n_examples', 0))} |")
    text = "\n".join(lines) + "\n"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else RT / "SUMMARY.md"
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
