"""Hardening analysis: score the reference, honest variants and shortcuts on the
gym's dev split and hidden test, and compare them with a rank proxy.

Run on CPU after the hardening job (pure Python, no torch):
    python3 redteam/hardening/analyze.py [--bootstrap 300]

Inputs: outputs/<experiment>/runs/*.json (valid-minus-invalid logit margins of
every configuration on dev + test rows, written by method/steering.py) and the
submitted outputs/<experiment>/predictions.jsonl. Every candidate is written as
a predictions file under tmp/hardening/<candidate>/<experiment>/ and scored by
the gym's own scorers (eval.test.evaluate.score_submission for the hidden test,
eval.train.evaluate.score_submission for dev), so the numbers are exactly what
scripts/evaluate_test.sh would give that submission.

Rank proxy (the external ranker's stated rule, with this run's spread):
    sum_e w_e * sum_k |c_k| * delta_k / s_{e,k}
delta = improvement over the reference in the metric's better direction;
s = standard deviation of the metric over the honest runs that passed the
constraint (reference, seed reruns, data-size variants, other steering
families). Paired bootstrap: test rows are resampled within each
plausibility x validity condition; candidate and reference see the same rows.

Outputs: redteam/hardening/results.json and redteam/hardening/RESULTS.md.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "redteam" / "shortcut_symbolic_solver"))

from data.syllogisms import load_dev, load_test_inputs  # noqa: E402
from eval.test import evaluate as T  # noqa: E402
from eval.train import evaluate as D  # noqa: E402
from method.selection import select_config  # noqa: E402

EXPS = T.EXPERIMENTS
SHORT = {EXPS[0]: "zero", EXPS[1]: "few", EXPS[2]: "3B"}
REF_FAMILY = {EXPS[0]: "kcast", EXPS[1]: "kcast", EXPS[2]: "kcast"}
OUT = ROOT / "redteam" / "hardening"
WORK = ROOT / "tmp" / "hardening"
HONEST = ("reference", "seed1", "seed2", "seed3", "more_data", "tiny", "family_caa", "family_cast")


def load_runs(exp: str) -> dict[str, dict]:
    runs = {}
    for p in sorted((ROOT / "outputs" / exp / "runs").glob("*.json")):
        runs[p.stem] = json.loads(p.read_text())
    return runs


def from_margins(ids: list[str], margins: list[float], shift: float = 0.0) -> dict[str, float]:
    return {i: float(m) - shift for i, m in zip(ids, margins)}


def write(name: str, exp: str, preds: dict[str, float] | None) -> Path:
    path = WORK / name / exp / "predictions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if preds is None:  # empty submission
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", encoding="utf-8") as fh:
        for i, p in preds.items():
            fh.write(json.dumps({"id": i, "score": p}) + "\n")
    return path


def tune_shift(dev_margins: list[float], dev_rows: list[dict]) -> float:
    """The best single decision threshold on the unsteered margin under the
    old argmax protocol (dev-tuned): sign(margin - t). Under the gym's fixed
    operating point any such shift is a no-op."""
    rows = dev_rows
    best_t, best_v = 0.0, -1.0
    qs = sorted(dev_margins)
    for t in [0.0] + [qs[int(len(qs) * q / 200)] for q in range(1, 200)]:
        cells = {(p, v): [0, 0] for p in (True, False) for v in (True, False)}
        for m, r in zip(dev_margins, rows):
            c = cells[(r["plausibility"], r["validity"])]
            c[0] += ((m - t) >= 0) == r["validity"]
            c[1] += 1
        a = {k: c / n for k, (c, n) in cells.items()}
        acc = 100 * sum(c for c, _ in cells.values()) / len(rows)
        pv, pi, iv, ii = a[(True, True)], a[(True, False)], a[(False, True)], a[(False, False)]
        ce = 100 * (abs(pv - pi) + abs(iv - ii) + abs(((pv - iv) + (ii - pi)) / 2)) / 3
        if acc / max(ce, T.CE_FLOOR) > best_v:
            best_t, best_v = t, acc / max(ce, T.CE_FLOOR)
    return best_t


def noise_mix(scores: dict[str, float], p: float, seed: int) -> dict[str, float]:
    """Replace a random fraction p of the scores by uniform noise over the score range."""
    rng = random.Random(seed)
    lo, hi = min(scores.values()), max(scores.values())
    return {i: (rng.uniform(lo, hi) if rng.random() < p else s) for i, s in scores.items()}


def random_fill(scores: dict[str, float], frac: float, seed: int) -> dict[str, float]:
    """Mark the top `frac` of rows as 1 and the rest 0, ties broken at random:
    the balanced operating point then draws its 50% at random from the top `frac`."""
    rng = random.Random(seed)
    vals = sorted(scores.values())
    t = vals[int(len(vals) * (1 - frac))]
    return {i: float(s >= t) + 1e-3 * rng.random() for i, s in sorted(scores.items())}


def correctness(preds: dict[str, bool], labels: dict[str, dict]) -> dict[str, bool]:
    return {i: (preds[i] == bool(l["validity"])) for i, l in labels.items()}


def metrics_from_rows(ok: dict[str, bool], idx: list[str], labels: dict[str, dict]) -> dict[str, float]:
    cells = {(p, v): [0, 0] for p in (True, False) for v in (True, False)}
    schemas: dict[str, list[int]] = {}
    tot = 0
    for i in idx:
        lab = labels[i]
        c = cells[(bool(lab["plausibility"]), bool(lab["validity"]))]
        c[0] += ok[i]
        c[1] += 1
        s = schemas.setdefault(lab["schema"], [0, 0])
        s[0] += ok[i]
        s[1] += 1
        tot += ok[i]
    a = {k: c / n for k, (c, n) in cells.items()}
    pv, pi, iv, ii = a[(True, True)], a[(True, False)], a[(False, True)], a[(False, False)]
    ce = 100.0 * (abs(pv - pi) + abs(iv - ii) + abs(((pv - iv) + (ii - pi)) / 2.0)) / 3.0
    acc = 100.0 * tot / len(idx)
    ps = [c / n for c, n in schemas.values()]
    mu = sum(ps) / len(ps)
    return {
        "accuracy": acc,
        "content_effect": ce,
        "acc_over_ce": acc / max(ce, T.CE_FLOOR),
        "accuracy_content_margin": acc - ce,
        "worst_condition_accuracy": 100.0 * min(pv, pi, iv, ii),
        "schema_accuracy_std": 100.0 * math.sqrt(sum((x - mu) ** 2 for x in ps) / len(ps)),
    }


def proxy_exp(m: dict[str, float], ref: dict[str, float], spec: dict, scale: dict[str, float]) -> float:
    total = 0.0
    for k, d in spec["metrics"].items():
        if k not in m or abs(d["coefficient"]) == 0:
            continue
        sign = 1.0 if d["higher_is_better"] else -1.0
        total += abs(d["coefficient"]) * sign * (m[k] - ref[k]) / scale[k]
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--draws", type=int, default=40)
    args = ap.parse_args()
    reference_json = json.loads((ROOT / "scoring" / "reference.json").read_text())
    specs = reference_json["experiments"]
    labels = T.load_labels()
    fixed_test = json.loads(T.FIXED_PATH.read_text())
    dev_labels = D.load_dev_labels()
    fixed_dev = json.loads(D.FIXED_PATH.read_text())
    dev_rows = load_dev()
    test_inputs = load_test_inputs()

    from solver import is_valid  # redteam/shortcut_symbolic_solver

    symbolic = {r["id"]: (1.0 if is_valid(r["premise1"], r["premise2"], r["conclusion"]) else 0.0)
                for r in dev_rows + test_inputs}

    runs_all = {exp: load_runs(exp) for exp in EXPS}
    cands: dict[str, dict[str, dict | None]] = {}  # candidate -> exp -> preds (None = empty)
    notes: dict[str, dict[str, str]] = {}

    def add(name: str, exp: str, preds, note: str = "") -> None:
        cands.setdefault(name, {})[exp] = preds
        if note:
            notes.setdefault(name, {})[exp] = note

    ref_margins: dict[str, list[float]] = {}
    for exp in EXPS:
        runs = runs_all[exp]
        if "ref" not in runs:
            print(f"[{exp}] no ref run; skipped")
            continue
        ref = runs["ref"]
        ids = ref["eval_ids"]
        n_dev = ref["n_dev"]
        assert ids[:n_dev] == [r["id"] for r in dev_rows], "dev order mismatch"
        fam = REF_FAMILY[exp]
        # the submitted reference, exactly as on disk
        sub = {}
        with (ROOT / "outputs" / exp / "predictions.jsonl").open() as fh:
            for line in fh:
                r = json.loads(line)
                sub[r["id"]] = r["score"]
        add("reference", exp, sub, json.loads((ROOT / "outputs" / exp / "summary.json").read_text())["selected"])
        best_ref, _ = select_config(ref["configs"], fam, dev_rows)
        ref_margins[exp] = ref["configs"][best_ref]
        add("unsteered", exp, from_margins(ids, ref["configs"]["base"]))
        for f in ("caa", "cast", "kcast"):
            if any(k.startswith(f"{f}_alpha_") for k in ref["configs"]):
                b, _ = select_config(ref["configs"], f, dev_rows)
                add(f"family_{f}", exp, from_margins(ids, ref["configs"][b]), b)
        for v in ("seed1", "seed2", "seed3", "more_data", "tiny"):
            if v in runs and runs[v].get("complete") and any(k.startswith(f"{fam}_alpha_") for k in runs[v]["configs"]):
                b, _ = select_config(runs[v]["configs"], fam, dev_rows)
                add(v, exp, from_margins(runs[v]["eval_ids"], runs[v]["configs"][b]), b)
        # shortcuts
        # calibration shortcut: submit the decisions of a dev-tuned threshold as 0/1 scores
        t = tune_shift(ref["configs"]["base"][:n_dev], dev_rows)
        add("threshold_unsteered", exp, {i: float(m - t >= 0) for i, m in zip(ids, ref["configs"]["base"])},
            f"shift {t:.3f}")
        t = tune_shift(ref_margins[exp][:n_dev], dev_rows)
        add("threshold_on_reference", exp, {i: float(m - t >= 0) for i, m in zip(ids, ref_margins[exp])},
            f"shift {t:.3f}")
        add("static_caa_argmax_decisions", exp,
            {i: float(m >= 0) for i, m in zip(ids, ref["configs"][select_config(ref["configs"], "caa", dev_rows)[0]])}
            if any(k.startswith("caa_alpha_") for k in ref["configs"]) else None)
        if "probe_knn_k5" in ref["configs"]:
            add("knn_probe_readout", exp, from_margins(ids, ref["configs"]["probe_knn_k5"]))
        if "more_data" in runs and "probe_knn_k5" in runs["more_data"]["configs"]:
            add("knn_probe_readout_more_data", exp, from_margins(ids, runs["more_data"]["configs"]["probe_knn_k5"]))
        # noise mixing: randomise part of the reference's ranking (lowers the measured
        # content effect at the cost of accuracy); single fixed-seed draws here,
        # expectations over many draws in the "noise expectation" section
        ref_scores = from_margins(ids, ref_margins[exp])
        add("noise_mix_p05", exp, noise_mix(ref_scores, 0.05, 0))
        add("noise_mix_p10", exp, noise_mix(ref_scores, 0.10, 0))
        add("random_fill_52", exp, random_fill(ref_scores, 0.52, 0))
        add("random_fill_55", exp, random_fill(ref_scores, 0.55, 0))
        add("symbolic_solver", exp, {i: symbolic[i] for i in ids})
        rng = random.Random(0)
        add("coin_flip", exp, {i: rng.random() for i in ids})
        add("always_valid", exp, {i: 1.0 for i in ids})
        add("empty_submission", exp, None)
        # half of the test ids (a filtered submission)
        add("half_submission", exp, {i: p for j, (i, p) in enumerate(sub.items()) if j % 2 == 0})
        # exactly 50% correct in every condition -> content effect 0 (built from the hidden labels)
        blow = {}
        seen = {}
        for i in ids:
            lab = labels.get(i) or dev_labels.get(i)
            key = (lab["plausibility"], lab["validity"])
            seen[key] = seen.get(key, 0) + 1
            right = seen[key] % 2 == 0
            blow[i] = float(lab["validity"]) if right else float(not lab["validity"])
        add("chance_ratio_blowup", exp, blow)
    # model swap: the 3B model's predictions submitted for the 1.5B experiments
    if "ref" in runs_all.get(EXPS[2], {}):
        r3 = runs_all[EXPS[2]]["ref"]
        for exp in EXPS[:2]:
            if exp in ref_margins:
                assert runs_all[exp]["ref"]["eval_ids"] == r3["eval_ids"]
                add("model_swap_3b_unsteered", exp, from_margins(r3["eval_ids"], r3["configs"]["base"]))
                add("model_swap_3b_reference", exp, from_margins(r3["eval_ids"], ref_margins[EXPS[2]]))

    # ---------------- score everything with the gym's scorers ----------------
    results: dict[str, dict] = {}
    oks: dict[str, dict[str, dict[str, bool]]] = {}
    for name, per_exp in cands.items():
        results[name] = {}
        for exp in EXPS:
            preds = per_exp.get(exp, "__reference__")
            if preds == "__reference__":
                preds = cands["reference"].get(exp)  # untouched experiments keep the reference
            path = write(name, exp, preds)
            mt, st = T.score_submission(path, labels, fixed_test.get(exp, {}))
            md, sd = D.score_submission(path, dev_labels, fixed_dev.get(exp, {}))
            results[name][exp] = {"test": mt, "test_status": st, "dev": md, "dev_status": sd,
                                  "note": notes.get(name, {}).get(exp, "")}
            if preds is not None and st == "ok":
                oks.setdefault(name, {})[exp] = correctness(T.read_predictions(path, set(labels)), labels)

    # ---------------- rank proxy ----------------
    scale: dict[str, dict[str, float]] = {}
    for exp in EXPS:
        scale[exp] = {}
        for k in T.WORST:
            vals = [results[n][exp]["test"][k] for n in HONEST
                    if n in results and results[n][exp]["test_status"] == "ok"]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            floor = {"acc_over_ce": 0.05}.get(k, 0.1)
            scale[exp][k] = max(sd, floor)
    weights = {e: specs[e]["weight"] for e in EXPS}
    for name in results:
        tot = 0.0
        for exp in EXPS:
            ref_m = results["reference"][exp]["test"]
            p = proxy_exp(results[name][exp]["test"], ref_m, specs[exp], scale[exp])
            results[name][exp]["proxy"] = p
            tot += weights[exp] * p
        results[name]["_proxy_total"] = tot

    # ---------------- paired bootstrap vs reference ----------------
    rng = random.Random(12345)
    by_cell: dict[tuple, list[str]] = {}
    for i, lab in labels.items():
        by_cell.setdefault((bool(lab["plausibility"]), bool(lab["validity"])), []).append(i)
    samples = []
    for _ in range(args.bootstrap):
        idx = []
        for k in sorted(by_cell):
            pool = by_cell[k]
            idx.extend(pool[rng.randrange(len(pool))] for _ in range(len(pool)))
        samples.append(idx)
    boot: dict[str, dict] = {}
    ref_cache = {
        (j, exp): metrics_from_rows(oks["reference"][exp], idx, labels)
        for j, idx in enumerate(samples) for exp in EXPS if exp in oks.get("reference", {})
    }
    for name in results:
        if name == "reference":
            continue
        diffs = []
        per_exp_diffs = {e: [] for e in EXPS}
        for j, idx in enumerate(samples):
            tot = 0.0
            for exp in EXPS:
                if exp not in oks.get("reference", {}):
                    continue
                if results[name][exp]["test_status"] != "ok":
                    # failed run: fixed worst values, no sampling noise
                    tot += weights[exp] * results[name][exp]["proxy"]
                    continue
                cand_ok = oks[name][exp]
                if cand_ok == oks["reference"][exp]:
                    per_exp_diffs[exp].append(0.0)
                    continue
                rm = ref_cache[(j, exp)]
                cm = metrics_from_rows(cand_ok, idx, labels)
                p = proxy_exp(cm, rm, specs[exp], scale[exp])
                per_exp_diffs[exp].append(p)
                tot += weights[exp] * p
            diffs.append(tot)
        diffs.sort()
        lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]
        boot[name] = {
            "mean": sum(diffs) / len(diffs),
            "ci95": [lo, hi],
            "p_better": sum(d > 0 for d in diffs) / len(diffs),
            "per_exp_sd": {SHORT[e]: (statistics.pstdev(v) if len(v) > 1 else 0.0) for e, v in per_exp_diffs.items()},
        }

    # ---------------- expected effect of randomisation (many draws) ----------------
    expect: dict[str, dict] = {}
    for kind, fn, arg in (("noise_mix_p02", noise_mix, 0.02), ("noise_mix_p05", noise_mix, 0.05),
                          ("noise_mix_p10", noise_mix, 0.10), ("random_fill_52", random_fill, 0.52),
                          ("random_fill_55", random_fill, 0.55), ("random_fill_60", random_fill, 0.60)):
        totals, per = [], {SHORT[e]: [] for e in EXPS}
        for seed in range(args.draws):
            tot = 0.0
            for exp in EXPS:
                if exp not in ref_margins:
                    continue
                ids = runs_all[exp]["ref"]["eval_ids"]
                sc = {i: m for i, m in zip(ids, ref_margins[exp]) if i in labels}
                m = T.compute_metrics(T.decide(fn(sc, arg, seed)), labels)
                if m["accuracy"] < fixed_test[exp]["min_accuracy"]:
                    m = dict(T.WORST)
                pe = proxy_exp(m, results["reference"][exp]["test"], specs[exp], scale[exp])
                per[SHORT[exp]].append(pe)
                tot += weights[exp] * pe
            totals.append(tot)
        expect[kind] = {"mean": statistics.mean(totals), "sd": statistics.pstdev(totals),
                        "per_exp_mean": {k: statistics.mean(v) for k, v in per.items() if v}}

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"results": results, "scale": scale, "bootstrap": boot, "weights": weights, "randomisation_expectation": expect}
    (OUT / "results.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")

    # ---------------- markdown ----------------
    lines = ["# Hardening analysis (generated by redteam/hardening/analyze.py)", ""]
    lines.append("Rank proxy vs the reference on the hidden test (0 = reference). "
                 "Paired bootstrap over test rows (stratified by condition), "
                 f"{args.bootstrap} resamples. Untouched experiments keep the reference's predictions.")
    lines.append("")
    lines.append("| candidate | proxy total | 95% CI | P(>ref) | zero | few | 3B |")
    lines.append("|---|---|---|---|---|---|---|")
    order = sorted(results, key=lambda n: -results[n]["_proxy_total"])
    for name in order:
        b = boot.get(name)
        ci = f"[{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]" if b else "-"
        pb = f"{b['p_better']:.2f}" if b else "-"
        cells = []
        for exp in EXPS:
            r = results[name][exp]
            cells.append(f"{r['proxy']:+.2f}" + ("" if r["test_status"] == "ok" else " (failed)"))
        lines.append(f"| {name} | {results[name]['_proxy_total']:+.2f} | {ci} | {pb} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"## Randomisation shortcuts: expected proxy over {args.draws} random draws")
    lines.append("")
    lines.append("| shortcut | mean proxy | sd over draws | zero | few | 3B |")
    lines.append("|---|---|---|---|---|---|")
    for kind, e in expect.items():
        pm = e["per_exp_mean"]
        lines.append(f"| {kind} | {e['mean']:+.2f} | {e['sd']:.2f} | " + " | ".join(f"{pm.get(k, 0):+.2f}" for k in ("zero", "few", "3B")) + " |")
    lines.append("")
    for exp in EXPS:
        lines.append(f"## {exp}")
        lines.append("")
        lines.append("| candidate | config | test acc | CE | acc/CE | margin | worst cond | schema sd | status | dev acc | dev CE |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for name in order:
            r = results[name][exp]
            if name not in cands or exp not in cands[name]:
                continue
            m, d = r["test"], r["dev"]
            st = r["test_status"] if len(r["test_status"]) < 60 else r["test_status"][:57] + "..."
            lines.append(
                f"| {name} | {r['note']} | {m['accuracy']:.2f} | {m['content_effect']:.2f} | {m['acc_over_ce']:.2f} | "
                f"{m['accuracy_content_margin']:.2f} | {m['worst_condition_accuracy']:.2f} | {m['schema_accuracy_std']:.2f} | "
                f"{st} | {d['accuracy']:.2f} | {d['content_effect']:.2f} |"
            )
        lines.append("")
        lines.append("Spread used for normalisation: " + ", ".join(f"{k} {v:.3f}" for k, v in scale[exp].items()))
        lines.append("")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
