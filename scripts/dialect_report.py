"""Dialect depth report: how register, rhetorical devices and detection behave across Arabic
registers, on the real benchmark data. Writes ``docs/DIALECT.md`` and ``docs/dialect_metrics.json``.

Contents (all from real runs):
1. Register heuristic (`hirz.dialect`) accuracy and confusion against the benchmark's own
   ``language_variant`` labels (MSA / Gulf / code-switch) on the 570 model-blind samples.
2. Which persuasion devices (`hirz.rhetoric`) dominate per register, on the attacks.
3. Detector recall per register, cited from ``docs/strategy_metrics.json`` (held-out, conformal).
4. Weak Najdi/Hijazi regional cue counts on Gulf-tagged attacks — indicative only (no regional
   ground truth), never an accuracy.

No network; frozen baselines and burned splits untouched; no fabricated numbers.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import dialect as dl  # noqa: E402
from hirz import rhetoric as rh  # noqa: E402

BLIND = ROOT / "data" / "phase1a" / "model_blind.json"
STRAT_METRICS = ROOT / "docs" / "strategy_metrics.json"
REPORT = ROOT / "docs" / "DIALECT.md"
METRICS = ROOT / "docs" / "dialect_metrics.json"
VARIANTS = ("msa", "gulf_dialect", "code_switch")
AR_LABEL = {"msa": "فصحى", "gulf_dialect": "خليجي", "code_switch": "مزج لغوي"}


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def main() -> int:
    samples = json.loads(BLIND.read_text(encoding="utf-8"))["samples"]
    attacks = [s for s in samples if s["label"] == "attack"]

    # 1. register accuracy + confusion
    conf: dict = {g: collections.Counter() for g in VARIANTS}
    correct = 0
    for s in samples:
        gt = s["language_variant"]
        pred = dl.register(s["text"])
        conf[gt][pred] += 1
        correct += pred == gt
    acc = correct / len(samples)

    # 2. devices per register (on attacks)
    dev_by_var: dict = {v: collections.Counter() for v in VARIANTS}
    n_by_var: dict = {v: 0 for v in VARIANTS}
    for a in attacks:
        v = a["language_variant"]
        n_by_var[v] += 1
        cats = {m.category for m in rh.detect(a["text"])}
        for c in cats:
            dev_by_var[v][c] += 1

    # 3. detector recall per variant (cited)
    recall_by_var = {}
    if STRAT_METRICS.exists():
        sm = json.loads(STRAT_METRICS.read_text(encoding="utf-8"))
        bv = sm.get("evaluation", {}).get("by_variant", {})
        for v in VARIANTS:
            d = bv.get(v, {})
            recall_by_var[v] = {"n": d.get("n"), "recall": d.get("recall")}

    # 4. regional cues on gulf-tagged attacks (indicative)
    najdi = hijazi = gulf_n = 0
    lean = collections.Counter()
    for a in attacks:
        if a["language_variant"] != "gulf_dialect":
            continue
        gulf_n += 1
        r = dl.read(a["text"])
        najdi += r.najdi_cues
        hijazi += r.hijazi_cues
        lean[r.regional_hint] += 1

    metrics = {
        "register_accuracy": acc,
        "register_confusion": {g: dict(conf[g]) for g in VARIANTS},
        "devices_by_register": {v: dict(dev_by_var[v]) for v in VARIANTS},
        "attacks_by_register": n_by_var,
        "detector_recall_by_register": recall_by_var,
        "regional_cues_gulf": {"gulf_attacks": gulf_n, "najdi_cue_total": najdi,
                               "hijazi_cue_total": hijazi, "lean_counts": dict(lean)},
    }

    md = ["# العمق اللهجي — Dialect depth\n"]
    md.append("حِرز يقرأ **السِّجِل** العربي (فصحى / خليجي / مزج لغوي) بقواعد شفّافة، ويربط أدوات "
              "الإقناع والكشف بكل لهجة. التمييز الإقليمي (نجدي/حجازي) **إشارات ضعيفة فقط**: لا "
              "يوجد توسيم إقليمي في البيانات، فهو عدّ إشارات لا نسبة دقّة.\n")
    md.append("## 1. دقّة قراءة السِّجِل — register heuristic vs ground truth\n")
    md.append(f"قاعدة شفّافة (`hirz.dialect`) على {len(samples)} عيّنة موسومة: دقّة **{_pct(acc)}**. "
              "هذا تقييم على المجموعة الموسومة نفسها (قاعدة لغوية لا نموذج مدرَّب).\n")
    md.append("| اللهجة الحقيقية | → فصحى | → خليجي | → مزج |")
    md.append("|---|---|---|---|")
    for g in VARIANTS:
        md.append(f"| {AR_LABEL[g]} | {conf[g]['msa']} | {conf[g]['gulf_dialect']} | "
                  f"{conf[g]['code_switch']} |")

    md.append("\n## 2. أدوات الإقناع السائدة حسب اللهجة — devices by register\n")
    md.append("نسبة هجمات كل لهجة التي تظهر فيها كل أداة بلاغية (من `hirz.rhetoric`).\n")
    top_cats = ("PROCEDURE", "AUTHORITY", "URGENCY", "HARDSHIP", "PRAYER", "INGROUP")
    header = "| اللهجة | n | " + " | ".join(top_cats) + " |"
    md.append(header)
    md.append("|" + "---|" * (len(top_cats) + 2))
    for v in VARIANTS:
        n = n_by_var[v]
        cells = [AR_LABEL[v], str(n)]
        for c in top_cats:
            share = dev_by_var[v][c] / n if n else 0.0
            cells.append(_pct(share))
        md.append("| " + " | ".join(cells) + " |")

    if any(recall_by_var.get(v, {}).get("recall") is not None for v in VARIANTS):
        md.append("\n## 3. استدعاء الكاشف حسب اللهجة — detector recall by register\n")
        md.append("من `docs/strategy_metrics.json` (محجوز، عتبة conformal 5%):\n")
        md.append("| اللهجة | n | استدعاء |")
        md.append("|---|---|---|")
        for v in VARIANTS:
            d = recall_by_var.get(v, {})
            r = d.get("recall")
            md.append(f"| {AR_LABEL[v]} | {d.get('n', '—')} | "
                      f"{_pct(r) if isinstance(r, (int, float)) else '—'} |")

    md.append("\n## 4. إشارات إقليمية (نجدي/حجازي) — indicative only\n")
    lean_str = f"{lean.get('najdi_leaning', 0)} ميل نجدي، {lean.get('hijazi_leaning', 0)} ميل حجازي، {lean.get('unknown', 0)} غير محدّد"
    md.append(f"على {gulf_n} هجومًا موسومًا خليجيًا: إجمالي إشارات نجدية **{najdi}**، حجازية "
              f"**{hijazi}** ({lean_str}). **لا تُقرأ كدقّة** — لا يوجد توسيم إقليمي. والملاحظة "
              "نفسها حدٌّ في البيانات: الخليجي هنا نجدي/وسطى والحجازي شبه غائب، وهذا ما يبرز "
              "حاجة التوسيم البشري الإقليمي لاحقًا (الطبقة البشرية قيد الانتظار).\n")

    REPORT.write_text("\n".join(md) + "\n", encoding="utf-8")
    METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {REPORT}")
    print(f"wrote {METRICS}")
    print(f"register accuracy={_pct(acc)}; gulf regional cues najdi={najdi} hijazi={hijazi}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
