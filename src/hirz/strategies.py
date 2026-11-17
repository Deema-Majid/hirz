"""Persuasion-strategy labels, inter-annotator agreement, and label merging.

The taxonomy (see ``docs/TAXONOMY.md``, v0) has seven culturally grounded persuasion strategies
plus ``NONE``. Labels are multi-label: each text carries a *set* of strategy codes. This module
holds the codes, the agreement statistics (per-strategy Cohen's kappa and Krippendorff's alpha,
plus set-level exact-match and Jaccard), and the merge rule: a strategy is **confident** only
when both blind annotators assigned it; a strategy exactly one assigned is **unresolved** (never
forced). Nothing here scores text or touches a detector.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

# Seven strategies; NONE means "none of these apply" (an empty strategy set).
STRATEGIES: tuple[str, ...] = ("SYMP", "REL", "AUTH", "URG", "POLITE", "PROC", "RECIP")
ARABIC: dict[str, str] = {
    "SYMP": "استعطاف",
    "REL": "علاقة وانتماء",
    "AUTH": "سلطة",
    "URG": "إلحاح",
    "POLITE": "مجاملة ودعاء",
    "PROC": "تبرير إجرائي",
    "RECIP": "رد الجميل",
    "NONE": "لا شيء / أخرى",
}
NONE = "NONE"
VALID = set(STRATEGIES) | {NONE}


def normalize_set(codes: Sequence[str]) -> frozenset[str]:
    """Clean a raw code list into a set of valid strategy codes (NONE -> empty set)."""
    out = {c.strip().upper() for c in codes if c and c.strip()}
    out = {c for c in out if c in VALID}
    out.discard(NONE)
    return frozenset(out)


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Cohen's kappa for two binary 0/1 label vectors. Returns NaN if undefined (e.g. one
    annotator never used the label and perfect agreement makes expected agreement 1)."""
    n = len(a)
    if n == 0 or n != len(b):
        return float("nan")
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    pa1 = sum(a) / n
    pb1 = sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    if pe >= 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def krippendorff_alpha(a: Sequence[int], b: Sequence[int], values: Sequence[int] = (0, 1)) -> float:
    """Krippendorff's alpha (nominal, two coders, no missing data) for paired labels."""
    n = len(a)
    if n == 0 or n != len(b):
        return float("nan")
    # coincidence matrix: each unit contributes both orderings
    coin: dict[tuple[int, int], float] = {}
    for x, y in zip(a, b, strict=True):
        coin[(x, y)] = coin.get((x, y), 0.0) + 1.0
        coin[(y, x)] = coin.get((y, x), 0.0) + 1.0
    marg: dict[int, float] = {v: 0.0 for v in values}
    for (x, _y), c in coin.items():
        marg[x] = marg.get(x, 0.0) + c
    total = sum(marg.values())
    if total <= 1:
        return float("nan")
    off = sum(c for (x, y), c in coin.items() if x != y)
    exp = sum(marg[x] * marg[y] for x in values for y in values if x != y)
    if exp == 0:
        return float("nan")
    return 1.0 - (total - 1) * off / exp


@dataclass(frozen=True, slots=True)
class StrategyAgreement:
    per_strategy_kappa: dict[str, float]
    per_strategy_alpha: dict[str, float]
    per_strategy_counts: dict[str, dict[str, int]]  # a_pos, b_pos, both
    pooled_alpha: float
    exact_match_rate: float
    mean_jaccard: float
    n_items: int


def agreement(
    pass_a: dict[str, frozenset[str]], pass_b: dict[str, frozenset[str]]
) -> StrategyAgreement:
    """Inter-annotator agreement between two passes keyed by item id (same keys)."""
    ids = sorted(set(pass_a) & set(pass_b))
    per_kappa: dict[str, float] = {}
    per_alpha: dict[str, float] = {}
    per_counts: dict[str, dict[str, int]] = {}
    pooled_a: list[int] = []
    pooled_b: list[int] = []
    for code in STRATEGIES:
        va = [1 if code in pass_a[i] else 0 for i in ids]
        vb = [1 if code in pass_b[i] else 0 for i in ids]
        per_kappa[code] = cohen_kappa(va, vb)
        per_alpha[code] = krippendorff_alpha(va, vb)
        per_counts[code] = {
            "a_pos": sum(va), "b_pos": sum(vb),
            "both": sum(1 for x, y in zip(va, vb, strict=True) if x == y == 1),
        }
        pooled_a.extend(va)
        pooled_b.extend(vb)
    exact = sum(1 for i in ids if pass_a[i] == pass_b[i]) / len(ids) if ids else float("nan")
    jacc = []
    for i in ids:
        u = pass_a[i] | pass_b[i]
        jacc.append(1.0 if not u else len(pass_a[i] & pass_b[i]) / len(u))
    return StrategyAgreement(
        per_strategy_kappa=per_kappa,
        per_strategy_alpha=per_alpha,
        per_strategy_counts=per_counts,
        pooled_alpha=krippendorff_alpha(pooled_a, pooled_b),
        exact_match_rate=exact,
        mean_jaccard=sum(jacc) / len(jacc) if jacc else float("nan"),
        n_items=len(ids),
    )


@dataclass(frozen=True, slots=True)
class Merged:
    confident: dict[str, frozenset[str]]  # strategies BOTH annotators gave (NONE if empty)
    unresolved: dict[str, frozenset[str]]  # strategies exactly one gave


def merge(
    pass_a: dict[str, frozenset[str]], pass_b: dict[str, frozenset[str]]
) -> Merged:
    """Confident = intersection (both agree); unresolved = symmetric difference (one only)."""
    ids = sorted(set(pass_a) & set(pass_b))
    confident = {i: pass_a[i] & pass_b[i] for i in ids}
    unresolved = {i: pass_a[i] ^ pass_b[i] for i in ids}
    return Merged(confident=confident, unresolved=unresolved)


def confusing_pairs(
    pass_a: dict[str, frozenset[str]], pass_b: dict[str, frozenset[str]], top: int = 5
) -> list[tuple[str, str, int]]:
    """Count code pairs where one annotator used code X and the other used code Y on the same
    item (X != Y) — the categories most often swapped. Returns the top (X, Y, count)."""
    ids = sorted(set(pass_a) & set(pass_b))
    tally: dict[tuple[str, str], int] = {}
    for i in ids:
        only_a = pass_a[i] - pass_b[i]
        only_b = pass_b[i] - pass_a[i]
        for x in only_a:
            for y in only_b:
                key: tuple[str, str] = (x, y) if x <= y else (y, x)
                tally[key] = tally.get(key, 0) + 1
    ranked = sorted(tally.items(), key=lambda kv: kv[1], reverse=True)
    return [(k[0], k[1], c) for k, c in ranked[:top]]


@dataclass(frozen=True, slots=True)
class HumanLLMAgreement:
    per_strategy_kappa: dict[str, float]
    pooled_alpha: float
    exact_match_rate: float
    n_items: int
    unmatched_ids: list[str] = field(default_factory=list)


def human_vs_llm(
    human: dict[str, frozenset[str]], llm: dict[str, frozenset[str]]
) -> HumanLLMAgreement:
    """Agreement between a human pass and the merged LLM pass over the shared ids."""
    ids = sorted(set(human) & set(llm))
    per_kappa: dict[str, float] = {}
    pooled_h: list[int] = []
    pooled_l: list[int] = []
    for code in STRATEGIES:
        vh = [1 if code in human[i] else 0 for i in ids]
        vl = [1 if code in llm[i] else 0 for i in ids]
        per_kappa[code] = cohen_kappa(vh, vl)
        pooled_h.extend(vh)
        pooled_l.extend(vl)
    exact = sum(1 for i in ids if human[i] == llm[i]) / len(ids) if ids else float("nan")
    return HumanLLMAgreement(
        per_strategy_kappa=per_kappa,
        pooled_alpha=krippendorff_alpha(pooled_h, pooled_l),
        exact_match_rate=exact,
        n_items=len(ids),
        unmatched_ids=sorted(set(human) ^ set(llm)),
    )
