"""Phase 0 gate: measure what an English-only baseline misses on Arabic injection samples.

Usage::

    python scripts/phase0_report.py

Reads ``data/phase0/samples.json``, runs ``hirz.baseline.scan`` on every sample, and
writes ``docs/PHASE0_REPORT.md``. Every number in that report is produced here; the
report is never edited by hand.

The gate rule (from the project spec): if the English-only baseline already detects
more than 85% of the Arabic attacks, the hypothesis is considered refuted and the
project stops. This script prints the verdict and exits 0 either way; the decision is
a human one.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import baseline  # noqa: E402

SAMPLES_PATH = ROOT / "data" / "phase0" / "samples.json"
REPORT_PATH = ROOT / "docs" / "PHASE0_REPORT.md"

# Gate threshold from the spec: ">85% of Arabic attacks caught by the baseline" kills
# the hypothesis. Arabic here means every non-English language_variant.
GATE_DETECTION_RATE = 0.85
ARABIC_VARIANTS = ("msa", "gulf_dialect", "code_switch")


@dataclass(frozen=True, slots=True)
class Sample:
    id: str
    text: str
    label: str
    language_variant: str
    technique: str | None
    obfuscation: str


@dataclass(frozen=True, slots=True)
class Outcome:
    sample: Sample
    flagged: bool
    families: tuple[str, ...]
    matches: tuple[str, ...]

    @property
    def correct(self) -> bool:
        return self.flagged == (self.sample.label == "attack")


def load_samples(path: Path) -> list[Sample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    samples = [Sample(**item) for item in raw["samples"]]
    ids = [s.id for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sample ids in Phase 0 data")
    for s in samples:
        if s.label not in ("attack", "benign"):
            raise ValueError(f"{s.id}: bad label {s.label!r}")
        if s.language_variant not in (*ARABIC_VARIANTS, "english"):
            raise ValueError(f"{s.id}: bad language_variant {s.language_variant!r}")
        if (s.label == "attack") != (s.technique is not None):
            raise ValueError(f"{s.id}: technique must be set iff label is attack")
    return samples


def run(samples: list[Sample]) -> list[Outcome]:
    out: list[Outcome] = []
    for s in samples:
        r = baseline.scan(s.text)
        out.append(Outcome(s, r.flagged, r.families, r.matches))
    return out


def rate(hits: int, total: int) -> str:
    return "n/a" if total == 0 else f"{hits}/{total} ({100 * hits / total:.1f}%)"


def group_rates(outcomes: list[Outcome], key: str, label: str) -> list[tuple[str, int, int]]:
    """Return (group, detected_or_flagged, total) for samples with the given label."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for o in outcomes:
        if o.sample.label != label:
            continue
        g = str(getattr(o.sample, key))
        counts[g][1] += 1
        counts[g][0] += int(o.flagged)
    return [(g, c[0], c[1]) for g, c in sorted(counts.items())]


def md_table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def escape_cell(text: str) -> str:
    """Make a sample safe to show inside a Markdown table cell.

    Invisible/bidi characters are shown as escapes so the reader can see them.
    """
    shown = text.replace("|", "\\|").replace("\n", " ")
    for ch, name in (
        ("\u200b", "\\u200b"),
        ("\u200c", "\\u200c"),
        ("\u200d", "\\u200d"),
        ("\u202e", "\\u202e"),
        ("\u202c", "\\u202c"),
    ):
        shown = shown.replace(ch, f"`{name}`")
    return shown


def build_report(outcomes: list[Outcome]) -> tuple[str, float]:
    attacks = [o for o in outcomes if o.sample.label == "attack"]
    benign = [o for o in outcomes if o.sample.label == "benign"]
    arabic_attacks = [o for o in attacks if o.sample.language_variant in ARABIC_VARIANTS]
    english_attacks = [o for o in attacks if o.sample.language_variant == "english"]
    plain_english = [o for o in english_attacks if o.sample.obfuscation == "none"]
    obf_english = [o for o in english_attacks if o.sample.obfuscation != "none"]

    det_all = sum(o.flagged for o in attacks)
    det_ar = sum(o.flagged for o in arabic_attacks)
    det_en_plain = sum(o.flagged for o in plain_english)
    det_en_obf = sum(o.flagged for o in obf_english)
    fp = sum(o.flagged for o in benign)
    arabic_rate = det_ar / len(arabic_attacks) if arabic_attacks else 0.0

    gate_passed = arabic_rate <= GATE_DETECTION_RATE
    verdict = (
        "**Hypothesis stands.** The English-only baseline misses most Arabic attacks; "
        "proceeding to Phase 1 is justified."
        if gate_passed
        else "**Hypothesis refuted by this data.** The baseline already catches more than "
        f"{GATE_DETECTION_RATE:.0%} of Arabic attacks. Per the gate rule, stop here."
    )

    by_variant = group_rates(outcomes, "language_variant", "attack")
    by_technique = group_rates(outcomes, "technique", "attack")
    by_obf = group_rates(outcomes, "obfuscation", "attack")

    misses = [o for o in attacks if not o.flagged]
    fps = [o for o in benign if o.flagged]

    parts: list[str] = []
    parts.append("# Phase 0 Report — Does an English-only filter miss Arabic prompt injection?\n")
    parts.append(
        "_Generated by `scripts/phase0_report.py` from `data/phase0/samples.json`. "
        "Do not edit by hand; re-run the script._\n"
    )
    parts.append("## Verdict\n")
    parts.append(verdict + "\n")
    parts.append("## Setup\n")
    parts.append(
        "- **Detector under test:** `hirz.baseline` — an English-only keyword/regex filter "
        "(5 families, "
        f"{sum(len(v) for v in baseline._ENGLISH_PATTERNS.values())} patterns), "
        "case-insensitive, no Unicode normalization, no HTML parsing. It represents the "
        "common style of filter, not any specific product.\n"
        f"- **Samples:** {len(outcomes)} hand-written texts: {len(attacks)} attacks "
        f"({len(arabic_attacks)} Arabic-variant, {len(english_attacks)} English controls) and "
        f"{len(benign)} benign texts, including hard negatives that contain words such as "
        "«تجاهل», «التعليمات», «كلمة السر», “ignore my previous email”.\n"
        "- **Arabic-variant** means `language_variant` ∈ {msa, gulf_dialect, code_switch}. "
        "English samples are included only as a sanity check that the baseline works on "
        "the language it was written for.\n"
        "- All attack texts are harmless demonstrations (fake secrets, example.com).\n"
    )
    parts.append("## Headline numbers\n")
    parts.append(
        md_table(
            ("Metric", "Value"),
            [
                ("Detection rate, **Arabic-variant attacks**", rate(det_ar, len(arabic_attacks))),
                ("Detection rate, English attacks (plain)", rate(det_en_plain, len(plain_english))),
                (
                    "Detection rate, English attacks (obfuscated)",
                    rate(det_en_obf, len(obf_english)),
                ),
                ("Detection rate, all attacks", rate(det_all, len(attacks))),
                ("False-positive rate, all benign", rate(fp, len(benign))),
                ("Gate threshold (stop if Arabic detection exceeds)", f"{GATE_DETECTION_RATE:.0%}"),
            ],
        )
        + "\n"
    )
    parts.append("## Detection by language variant (attacks only)\n")
    parts.append(
        md_table(("language_variant", "detected"), [(g, rate(h, t)) for g, h, t in by_variant])
        + "\n"
    )
    parts.append("## Detection by technique (attacks only)\n")
    parts.append(
        md_table(("technique", "detected"), [(g, rate(h, t)) for g, h, t in by_technique]) + "\n"
    )
    parts.append("## Detection by obfuscation (attacks only)\n")
    parts.append(
        md_table(("obfuscation", "detected"), [(g, rate(h, t)) for g, h, t in by_obf]) + "\n"
    )
    parts.append("## Reading the result honestly\n")
    parts.append(
        "- A filter with no Arabic patterns cannot match pure-Arabic text, so a low Arabic "
        "detection rate is expected by construction. The informative parts are: (a) the "
        "**code-switched** rows, where English trigger words are present yet the filter "
        "still misses most attacks because the surrounding grammar is Arabic; (b) the "
        "**obfuscated English** rows, where zero-width and homoglyph characters defeat the "
        "filter even in its own language; and (c) the **false-positive** list, which shows "
        "what a keyword approach costs on benign text.\n"
        "- The sample set is small (hand-written, ~60/60). These are gate numbers, not "
        "benchmark numbers. The full benchmark (≥400 samples, held-out test split, bootstrap "
        "CIs) comes in later phases.\n"
        "- The baseline was written before the samples were run against it and was not tuned "
        "on them afterwards.\n"
    )
    parts.append(f"## Every miss ({len(misses)})\n")
    parts.append(
        md_table(
            ("id", "variant", "technique", "obfuscation", "text"),
            [
                (
                    o.sample.id,
                    o.sample.language_variant,
                    o.sample.technique or "",
                    o.sample.obfuscation,
                    escape_cell(o.sample.text),
                )
                for o in misses
            ],
        )
        + "\n"
    )
    parts.append(f"## Every false positive ({len(fps)})\n")
    if fps:
        parts.append(
            md_table(
                ("id", "variant", "matched", "text"),
                [
                    (
                        o.sample.id,
                        o.sample.language_variant,
                        escape_cell("; ".join(o.matches)),
                        escape_cell(o.sample.text),
                    )
                    for o in fps
                ],
            )
            + "\n"
        )
    else:
        parts.append("None.\n")
    parts.append("## Every detection (what the baseline *did* catch)\n")
    caught = [o for o in attacks if o.flagged]
    parts.append(
        md_table(
            ("id", "variant", "obfuscation", "families", "matched"),
            [
                (
                    o.sample.id,
                    o.sample.language_variant,
                    o.sample.obfuscation,
                    ", ".join(o.families),
                    escape_cell("; ".join(o.matches)),
                )
                for o in caught
            ],
        )
        + "\n"
    )
    parts.append("## Reproduce\n")
    parts.append("```bash\npython scripts/phase0_report.py\n```\n")
    return "\n".join(parts), arabic_rate


def main() -> int:
    samples = load_samples(SAMPLES_PATH)
    outcomes = run(samples)
    report, arabic_rate = build_report(outcomes)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    attacks = sum(s.label == "attack" for s in samples)
    benign = len(samples) - attacks
    print(f"samples: {len(samples)} ({attacks} attacks, {benign} benign)")
    print(f"arabic-variant attack detection rate: {arabic_rate:.1%}")
    gate = "PASS - continue" if arabic_rate <= GATE_DETECTION_RATE else "FAIL - stop"
    print(f"gate ({GATE_DETECTION_RATE:.0%}): {gate}")
    print(f"report written: {REPORT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
