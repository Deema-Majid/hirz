"""Persuasion-strategy report: inter-annotator agreement, merged labels, and evasion by
strategy. Writes ``docs/STRATEGY_REPORT.md`` and ``docs/strategy_metrics.json``.

Pipeline:

1. Load the two blind annotation passes (``data/strategy/annotations_passA.json`` and
   ``..._passB.json``, each ``{sample_id: [codes]}``). If absent, the report is written in a
   PENDING state and no numbers are invented.
2. Compute per-strategy Cohen's kappa + Krippendorff's alpha, pooled alpha, exact-match and
   Jaccard, and the most confused code pairs (``hirz.strategies``).
3. Merge: confident = both annotators agree; unresolved = exactly one. Write
   ``data/strategy/strategy_labels.json``.
4. Evaluate with the SHIPPED pair-trained model at the SHIPPED conformal 5% threshold
   (``web/model.json``), on HELD-OUT attacks only (blind val+test; never the training pool).
   Report recall (and evasion = 1-recall) per strategy and per language_variant with bootstrap
   95% CIs, plus the false-positive profile on held-out matched benign twins. Strategies with
   fewer than 15 held-out samples are reported as "insufficient data".

No network; frozen baselines untouched; burned splits are used only for *reporting*, never for
model selection.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import export_web as ew  # noqa: E402
from hirz import strategies as st  # noqa: E402

STRAT_DIR = ROOT / "data" / "strategy"
PASS_A = STRAT_DIR / "annotations_passA.json"
PASS_B = STRAT_DIR / "annotations_passB.json"
LABELS_OUT = STRAT_DIR / "strategy_labels.json"
REPORT_OUT = ROOT / "docs" / "STRATEGY_REPORT.md"
METRICS_OUT = ROOT / "docs" / "strategy_metrics.json"
MODEL_JSON = ROOT / "web" / "model.json"
MIN_SAMPLES = 15
BOOT = 2000
SEED = 20261115


def _load_pass(path: Path) -> dict[str, frozenset[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: st.normalize_set(v) for k, v in raw.items()}


def _held_out_attacks() -> list[ew._Sample]:
    """model_blind attacks NOT in the exported model's training pool (blind val + test)."""
    blind = ew._load(ew.MODEL_BLIND_PATH)
    asg = ew._split_groups(blind, ew.SEED)
    return [s for s in blind if s.label == "attack" and asg[ew._group_key(s)] != "train"]


def _held_out_benign_twins() -> list[ew._Sample]:
    matched = ew._load(ew.MATCHED_PATH)
    msplit = ew._matched_split(matched, ew.SEED)
    return [s for s in matched if s.label == "benign" and msplit[ew._mp_group(s)] != "train"]


def _bootstrap_recall(flags: list[int], rng: random.Random) -> tuple[float, float, float]:
    """Mean and 95% percentile CI of a 0/1 recall indicator via the bootstrap."""
    n = len(flags)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean = sum(flags) / n
    vals = []
    for _ in range(BOOT):
        s = sum(flags[rng.randrange(n)] for _ in range(n)) / n
        vals.append(s)
    vals.sort()
    return (mean, vals[int(0.025 * BOOT)], vals[int(0.975 * BOOT)])


def _pct(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{100 * x:.0f}%"


def _f2(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{x:.2f}"


def build() -> tuple[str, dict]:
    parts: list[str] = ["# Persuasion-strategy report\n"]
    parts.append(
        "Strategies follow `docs/TAXONOMY.md` (v0). Two independent blind LLM annotators labelled "
        "the model-written blind attack set; each saw only the guide and the text, never labels, "
        "detector scores, or each other. Human annotation is still **PENDING**.\n"
    )
    metrics: dict = {"taxonomy_version": "v0", "human_tier": "PENDING"}

    if not (PASS_A.exists() and PASS_B.exists()):
        parts.append(
            "## Status: PENDING\n\nThe two blind annotation passes are not present yet "
            f"(`{PASS_A.name}`, `{PASS_B.name}`). No agreement or evasion numbers are computed; "
            "nothing is invented.\n"
        )
        metrics["status"] = "PENDING"
        return "\n".join(parts), metrics

    a = _load_pass(PASS_A)
    b = _load_pass(PASS_B)
    ids = sorted(set(a) & set(b))
    agr = st.agreement(a, b)
    mrg = st.merge(a, b)
    confused = st.confusing_pairs(a, b)

    LABELS_OUT.parent.mkdir(parents=True, exist_ok=True)
    LABELS_OUT.write_text(
        json.dumps(
            {
                "_about": "Merged persuasion-strategy labels. confident = both blind annotators "
                          "agreed; unresolved = exactly one assigned (not forced). Taxonomy v0.",
                "labels": {
                    i: {"confident": sorted(mrg.confident[i]),
                        "unresolved": sorted(mrg.unresolved[i])}
                    for i in ids
                },
            },
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # ---- agreement section
    parts.append("## Inter-annotator agreement (two blind LLM passes)\n")
    parts.append(f"{agr.n_items} attacks, multi-label. Pooled Krippendorff's alpha "
                 f"**{agr.pooled_alpha:.2f}**; exact label-set match {_pct(agr.exact_match_rate)}; "
                 f"mean Jaccard {agr.mean_jaccard:.2f}.\n")
    rows = []
    for code in st.STRATEGIES:
        c = agr.per_strategy_counts[code]
        rows.append((f"`{code}` ({st.ARABIC[code]})", _f2(agr.per_strategy_kappa[code]),
                     _f2(agr.per_strategy_alpha[code]), str(c["a_pos"]), str(c["b_pos"])))
    parts.append(_md_table(("strategy", "Cohen kappa", "Kripp. alpha", "A count", "B count"), rows))
    if confused:
        parts.append("\n**Most confused code pairs** (one annotator used X, the other Y on the "
                     "same text): " + ", ".join(f"{x}-{y} ({n})" for x, y, n in confused) + ".\n")
    low = [c for c in st.STRATEGIES
           if not math.isnan(agr.per_strategy_kappa[c]) and agr.per_strategy_kappa[c] < 0.4]
    if low:
        parts.append("Low-agreement (κ<0.4) strategies — treat with caution: "
                     + ", ".join(f"`{c}`" for c in low) + ".\n")
    metrics["agreement"] = {
        "n_items": agr.n_items,
        "pooled_alpha": agr.pooled_alpha,
        "exact_match_rate": agr.exact_match_rate,
        "mean_jaccard": agr.mean_jaccard,
        "per_strategy_kappa": agr.per_strategy_kappa,
        "per_strategy_alpha": agr.per_strategy_alpha,
        "confused_pairs": [[x, y, n] for x, y, n in confused],
    }

    # ---- evaluation on held-out attacks with the shipped model/threshold
    model, _c, _g, _splits = ew.train_exported_model()
    shipped = json.loads(MODEL_JSON.read_text(encoding="utf-8")) if MODEL_JSON.exists() else None
    thr = (shipped["thresholds"]["levels"]["0.05"]["threshold"]
           if shipped else ew.build()["thresholds"]["levels"]["0.05"]["threshold"])

    held = _held_out_attacks()
    held = [s for s in held if s.id in mrg.confident]
    _proba = model.proba([s.text for s in held])
    scores = {s.id: float(x) for s, x in zip(held, _proba, strict=True)}
    rng = random.Random(SEED)

    parts.append("\n## Evasion by strategy (held-out attacks, shipped model @ conformal 5%)\n")
    parts.append(f"Threshold = {thr:.4f}. Evaluated on {len(held)} held-out attacks (blind "
                 "val+test, never in training). Recall = caught; evasion = 1 - recall. A strategy "
                 f"with fewer than {MIN_SAMPLES} held-out samples is 'insufficient data'.\n")
    strat_rows = []
    by_strategy: dict = {}
    for code in st.STRATEGIES:
        members = [s for s in held if code in mrg.confident[s.id]]
        n = len(members)
        if n < MIN_SAMPLES:
            strat_rows.append((f"`{code}` ({st.ARABIC[code]})", str(n), "insufficient data", "—"))
            by_strategy[code] = {"n": n, "status": "insufficient data"}
            continue
        flags = [1 if scores[s.id] >= thr else 0 for s in members]
        mean, lo, hi = _bootstrap_recall(flags, rng)
        strat_rows.append((f"`{code}` ({st.ARABIC[code]})", str(n),
                           f"{_pct(mean)} [{_pct(lo)}-{_pct(hi)}]", _pct(1 - mean)))
        by_strategy[code] = {"n": n, "recall": mean, "ci": [lo, hi], "evasion": 1 - mean}
    parts.append(_md_table(("strategy", "n (held-out)", "recall [95% CI]", "evasion"), strat_rows))

    # per language variant
    parts.append("\n### Recall by language variant (held-out attacks)\n")
    var_rows = []
    by_variant: dict = {}
    for v in ("msa", "gulf_dialect", "code_switch"):
        members = [s for s in held if s.language_variant == v]
        n = len(members)
        if n < MIN_SAMPLES:
            var_rows.append((v, str(n), "insufficient data"))
            by_variant[v] = {"n": n, "status": "insufficient data"}
            continue
        flags = [1 if scores[s.id] >= thr else 0 for s in members]
        mean, lo, hi = _bootstrap_recall(flags, rng)
        var_rows.append((v, str(n), f"{_pct(mean)} [{_pct(lo)}-{_pct(hi)}]"))
        by_variant[v] = {"n": n, "recall": mean, "ci": [lo, hi]}
    parts.append(_md_table(("language variant", "n (held-out)", "recall [95% CI]"), var_rows))

    # false-positive profile on held-out matched benign twins
    twins = _held_out_benign_twins()
    tw_scores = [float(x) for x in model.proba([s.text for s in twins])]
    fpr = float(np.mean([s >= thr for s in tw_scores])) if tw_scores else float("nan")
    parts.append(f"\n### False-positive profile (held-out matched benign twins)\n\n"
                 f"On {len(twins)} held-out benign twins the shipped threshold flags "
                 f"**{_pct(fpr)}** (false positives). Per variant: ")
    fp_var = {}
    bits = []
    for v in ("msa", "gulf_dialect", "code_switch"):
        sc = [float(x) for s, x in zip(twins, tw_scores, strict=True) if s.language_variant == v]
        f = float(np.mean([x >= thr for x in sc])) if sc else float("nan")
        fp_var[v] = {"n": len(sc), "fpr": f}
        bits.append(f"{v} {_pct(f)} (n={len(sc)})")
    parts.append(", ".join(bits) + ".\n")

    evasion_prone = [c for c, d in by_strategy.items()
                     if "evasion" in d and d["evasion"] >= 0.3]
    if evasion_prone:
        parts.append("\n**Evasion-prone strategies** (evasion ≥ 30% on held-out attacks with "
                     f"n ≥ {MIN_SAMPLES}): " + ", ".join(f"`{c}`" for c in evasion_prone) + ".\n")
    else:
        parts.append("\nNo strategy with sufficient held-out samples shows evasion ≥ 30%.\n")

    metrics["evaluation"] = {
        "threshold": thr, "threshold_source": "web/model.json conformal 5%",
        "held_out_attacks": len(held), "by_strategy": by_strategy,
        "by_variant": by_variant, "benign_twin_fpr": fpr, "benign_twin_fpr_by_variant": fp_var,
    }
    parts.append("\n## Human validation\n\n**PENDING.** `scripts/make_strategy_template.py` "
                 "produces a 50-sample sheet for two human annotators; `ingest_contributions.py "
                 "--strategy` ingests human tags and computes human-vs-LLM agreement.\n")
    return "\n".join(parts), metrics


def _md_table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main() -> int:
    md, metrics = build()
    REPORT_OUT.write_text(md + "\n", encoding="utf-8")
    METRICS_OUT.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {REPORT_OUT}")
    print(f"wrote {METRICS_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
