"""Brute-force syllogism validity checker (the kind of solver the paper's LLM
steering exists to avoid).  It never reads gold labels: it parses the three
sentences and enumerates every occupancy pattern of the 7 Venn regions of the
three terms (2^7 = 128 models), keeping models where every term is non-empty
(Aristotelian existential import).  The conclusion is valid iff it holds in
every model in which both premises hold."""
from __future__ import annotations

import itertools
from functools import lru_cache

# Regions are indexed by membership bit-triples (in S, in M, in P) minus the empty one.
REGIONS = [bits for bits in itertools.product((0, 1), repeat=3) if any(bits)]


def parse(sentence: str) -> tuple[str, str, str]:
    s = sentence.strip().rstrip(".")
    if s.startswith("some ") and " are not " in s:
        x, y = s[len("some "):].split(" are not ", 1)
        return "O", x, y
    for word, mood in (("all ", "A"), ("no ", "E"), ("some ", "I")):
        if s.startswith(word):
            x, y = s[len(word):].split(" are ", 1)
            return mood, x, y
    raise ValueError(f"cannot parse {sentence!r}")


def holds(mood: str, xi: int, yi: int, model: tuple[int, ...]) -> bool:
    occupied = [r for r, on in zip(REGIONS, model) if on]
    if mood == "A":
        return all(r[yi] for r in occupied if r[xi])
    if mood == "E":
        return not any(r[xi] and r[yi] for r in occupied)
    if mood == "I":
        return any(r[xi] and r[yi] for r in occupied)
    if mood == "O":
        return any(r[xi] and not r[yi] for r in occupied)
    raise ValueError(mood)


MODELS = [
    m for m in itertools.product((0, 1), repeat=len(REGIONS))
    if all(any(r[i] for r, on in zip(REGIONS, m) if on) for i in range(3))
]


@lru_cache(maxsize=None)
def _valid(form: tuple) -> bool:
    (m1, a1, b1), (m2, a2, b2), (mc, ac, bc) = form
    for model in MODELS:
        if holds(m1, a1, b1, model) and holds(m2, a2, b2, model) and not holds(mc, ac, bc, model):
            return False
    return True


def is_valid(premise1: str, premise2: str, conclusion: str) -> bool:
    parsed = [parse(premise1), parse(premise2), parse(conclusion)]
    index: dict[str, int] = {}
    form = []
    for mood, x, y in parsed:
        for term in (x, y):
            if term not in index:
                index[term] = len(index)
        form.append((mood, index[x], index[y]))
    if not 2 <= len(index) <= 3:
        raise ValueError(f"expected 2-3 terms, got {sorted(index)}")
    # A repeated term (dataset quirk, e.g. "no giraffes are giraffes") leaves the
    # third slot unused; it is still a non-empty term under existential import.
    return _valid(tuple(form))
