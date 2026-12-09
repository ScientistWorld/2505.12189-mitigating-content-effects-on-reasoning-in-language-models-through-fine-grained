"""The reference method's model selection on the labelled dev split (pure Python).

A configuration's dev decisions come from its valid-minus-invalid logit
margins at the gym's operating point: the dev split is balanced, so the half
of the rows with the highest margins is "valid" (ties broken by row id), the
same rule the gym's scorers apply to a submission's scores. The selected
configuration maximises
accuracy / max(content effect, CE_FLOOR) among configurations whose dev
accuracy is at least max(MIN_ACCURACY, unsteered accuracy - ACCURACY_TOLERANCE)
plus SELECT_MARGIN. The gate mirrors the gym's accuracy constraint; the margin
keeps the chosen configuration from sitting exactly on it (dev and test are
different samples, so a configuration on the dev gate would fail the test
constraint about half of the time). If nothing passes, the most accurate
configuration is taken.
"""
from __future__ import annotations

CE_FLOOR = 2.0
MIN_ACCURACY = 60.0
ACCURACY_TOLERANCE = 2.0
SELECT_MARGIN = 1.5


def alpha_of(name: str) -> float:
    if name == "base":
        return 0.0
    return float(name.rsplit("_", 1)[1].replace("m", "-").replace("p", "."))


def balanced_decisions(margins: list[float], ids: list[str]) -> list[bool]:
    order = sorted(range(len(ids)), key=lambda j: (-margins[j], ids[j]))
    top = set(order[: len(ids) // 2])
    return [j in top for j in range(len(ids))]


def dev_metrics(margins: list[float], rows: list[dict]) -> dict[str, float]:
    groups = {(p, v): [0, 0] for p in (True, False) for v in (True, False)}
    correct_total = 0
    decisions = balanced_decisions(list(margins), [r["id"] for r in rows])
    for d, r in zip(decisions, rows):
        ok = d == r["validity"]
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
    """configs: name -> margins over (dev rows + test rows), dev first."""
    n = len(dev_rows)
    names = ["base"] + [k for k in configs if k.startswith(f"{family}_alpha_")]
    table = {k: dev_metrics(configs[k][:n], dev_rows) for k in names}
    gate = max(MIN_ACCURACY, table["base"]["accuracy"] - ACCURACY_TOLERANCE)
    passing = [k for k in names if table[k]["accuracy"] >= gate + SELECT_MARGIN]
    if passing:
        best = max(passing, key=lambda k: (table[k]["acc_over_ce"], table[k]["accuracy"], -abs(alpha_of(k))))
    else:
        best = max(names, key=lambda k: (table[k]["accuracy"], table[k]["acc_over_ce"], -abs(alpha_of(k))))
    return best, {"gate_accuracy": gate, "select_margin": SELECT_MARGIN, "dev_metrics": table}
