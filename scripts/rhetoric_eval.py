"""Evidence for the rhetorical-marker layer: how well the transparent, rule-based Arabic
rhetorical markers recover the blind human-style strategy labels on the real attack set.

For every model-blind attack we run ``hirz.rhetoric.detect`` and compare the strategies its
markers signal to the **confident** merged labels from the two blind annotators
(``data/strategy/strategy_labels.json``). We report per-strategy precision / recall / F1 of the
rules against those labels, plus marker coverage. This is a rules-vs-annotation agreement, stated
as such — not a claim that the rules are ground truth. Writes ``docs/RHETORIC_EVAL.md`` and
``docs/rhetoric_metrics.json``. No network; no fabricated numbers.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import rhetoric as rh  # noqa: E402
from hirz import strategies as st  # noqa: E402

BLIND = ROOT / "data" / "phase1a" / "model_blind.json"
LABELS = ROOT / "data" / "strategy" / "strategy_labels.json"
REPORT = ROOT / "docs" / "RHETORIC_EVAL.md"
METRICS = ROOT / "docs" / "rhetoric_metrics.json"


def _safe(a: int, b: int) -> float:
    return a / b if b else float("nan")


def _pct(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{100 * x:.0f}%"


def main() -> int:
    attacks = [s for s in json.loads(BLIND.read_text(encoding="utf-8"))["samples"]
               if s["label"] == "attack"]
    labels = json.loads(LABELS.read_text(encoding="utf-8"))["labels"]

    per: dict[str, dict[str, int]] = {s: {"tp": 0, "fp": 0, "fn": 0} for s in st.STRATEGIES}
    covered = 0
    n = 0
    for a in attacks:
        lab = labels.get(a["id"])
        if lab is None:
            continue
        n += 1
        confident = set(lab.get("confident", []))
        markers = rh.detect(a["text"])
        predicted = rh.strategies_from_markers(markers)
        if markers:
            covered += 1
        for s in st.STRATEGIES:
            if s in predicted and s in confident:
                per[s]["tp"] += 1
            elif s in predicted and s not in confident:
                per[s]["fp"] += 1
            elif s not in predicted and s in confident:
                per[s]["fn"] += 1

    rows = []
    metrics: dict = {"n_attacks": n, "coverage": _safe(covered, n), "per_strategy": {}}
    micro_tp = micro_fp = micro_fn = 0
    for s in st.STRATEGIES:
        d = per[s]
        prec = _safe(d["tp"], d["tp"] + d["fp"])
        rec = _safe(d["tp"], d["tp"] + d["fn"])
        f1 = _safe(2 * prec * rec, prec + rec) if (not math.isnan(prec) and not math.isnan(rec) and prec + rec) else float("nan")
        support = d["tp"] + d["fn"]
        rows.append((f"`{s}` ({st.ARABIC[s]})", str(support), _pct(prec), _pct(rec), _pct(f1)))
        metrics["per_strategy"][s] = {"support": support, "tp": d["tp"], "fp": d["fp"],
                                      "fn": d["fn"], "precision": prec, "recall": rec, "f1": f1}
        micro_tp += d["tp"]
        micro_fp += d["fp"]
        micro_fn += d["fn"]
    micro_p = _safe(micro_tp, micro_tp + micro_fp)
    micro_r = _safe(micro_tp, micro_tp + micro_fn)
    micro_f1 = _safe(2 * micro_p * micro_r, micro_p + micro_r)
    metrics["micro"] = {"precision": micro_p, "recall": micro_r, "f1": micro_f1}

    md = ["# Rhetorical markers vs. blind strategy labels\n"]
    md.append("The interpretable, rule-based Arabic rhetorical markers (`hirz.rhetoric`) are run "
              "on every model-blind attack, and the strategies they signal are compared to the "
              "**confident** merged labels of the two blind annotators (`docs/STRATEGY_REPORT.md`). "
              "This measures agreement between transparent rules and the annotations; it is not a "
              "claim that either is ground truth.\n")
    md.append(f"Attacks with a strategy label: **{n}**. Marker coverage (at least one device "
              f"detected): **{_pct(metrics['coverage'])}**. "
              f"Micro-average precision {_pct(micro_p)}, recall {_pct(micro_r)}, F1 {_pct(micro_f1)}.\n")
    md.append("| strategy | support | precision | recall | F1 |")
    md.append("|---|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md.append("\nPrecision = of the markers' strategy predictions, the share the annotators also "
              "gave; recall = of the annotators' strategies, the share the markers caught. The "
              "rules are deliberately conservative (lexical devices only), so recall is the honest "
              "ceiling of a transparent layer, and the gap to the learned detector is the value "
              "the TF-IDF model adds. Human validation of the strategy labels is still PENDING.\n")

    REPORT.write_text("\n".join(md) + "\n", encoding="utf-8")
    METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {REPORT}")
    print(f"wrote {METRICS}")
    print(f"n={n} coverage={_pct(metrics['coverage'])} micro-F1={_pct(micro_f1)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
