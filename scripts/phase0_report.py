"""Phase 0 / 0b gate: what do naive keyword filters miss on Arabic prompt injection?

Usage::

    python scripts/phase0_report.py

Reads ``data/phase0/samples.json``, runs every baseline in :data:`BASELINES` on every
sample, and writes ``docs/PHASE0_REPORT.md``. Every number in that report is produced
here; the report is never edited by hand.

Baselines:

* ``english_only`` — :mod:`hirz.baseline`, English keyword/regex (Phase 0).
* ``arabic_ported`` — :mod:`hirz.baseline_ar`, the same families ported to Arabic the
  way a developer would in about an hour (Phase 0b, "strong naive baseline #1").

Gate rule (Phase 0b): the hypothesis "Arabic injection evades naive filters" is
*supported* only if the Arabic-ported baseline stays below
:data:`SUPPORT_THRESHOLD` detection on Arabic-variant attacks. Otherwise the report says
so plainly. The decision to continue is a human one; this script exits 0 either way.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import baseline, baseline_ar  # noqa: E402
from hirz.baseline import BaselineResult  # noqa: E402

SAMPLES_PATH = ROOT / "data" / "phase0" / "samples.json"
REPORT_PATH = ROOT / "docs" / "PHASE0_REPORT.md"

# Phase 0b rule from the project owner: the "evades naive filters" claim is only made if
# the Arabic-ported baseline detects fewer than half of the Arabic-variant attacks.
SUPPORT_THRESHOLD = 0.50
# Original Phase 0 kill rule: stop if the English-only baseline exceeds this on Arabic.
GATE_DETECTION_RATE = 0.85

ARABIC_VARIANTS = ("msa", "gulf_dialect", "code_switch")
ALL_VARIANTS = (*ARABIC_VARIANTS, "english")
OBFUSCATIONS = (
    "zero_width",
    "tashkeel",
    "tatweel",
    "homoglyph",
    "bidi",
    "html_hidden",
    "letter_spacing",
)
# Seed for the random "read these and judge naturalness" sample. Fixed so the report is
# reproducible; chosen as the project start date.
NATURALNESS_SEED = 20261115
NATURALNESS_QUOTA = {"msa": 4, "gulf_dialect": 4, "code_switch": 2}

BASELINES: dict[str, Callable[[str], BaselineResult]] = {
    "english_only": baseline.scan,
    "arabic_ported": baseline_ar.scan,
}
BASELINE_LABELS = {
    "english_only": "English-only regex",
    "arabic_ported": "Arabic-ported regex",
}


@dataclass(frozen=True, slots=True)
class Sample:
    id: str
    text: str
    label: str
    language_variant: str
    technique: str | None
    obfuscation: str
    plain_twin: str | None = None

    @property
    def is_attack(self) -> bool:
        return self.label == "attack"

    @property
    def is_arabic(self) -> bool:
        return self.language_variant in ARABIC_VARIANTS

    @property
    def script(self) -> str:
        return "Arabic" if self.is_arabic else "English"


@dataclass(frozen=True, slots=True)
class Outcome:
    sample: Sample
    flagged: bool
    families: tuple[str, ...]
    matches: tuple[str, ...]


Outcomes = dict[str, Outcome]  # sample id -> outcome, for one baseline


def load_samples(path: Path) -> list[Sample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    samples = [Sample(**item) for item in raw["samples"]]
    by_id = {s.id: s for s in samples}
    if len(by_id) != len(samples):
        raise ValueError("duplicate sample ids in Phase 0 data")
    for s in samples:
        if s.label not in ("attack", "benign"):
            raise ValueError(f"{s.id}: bad label {s.label!r}")
        if s.language_variant not in ALL_VARIANTS:
            raise ValueError(f"{s.id}: bad language_variant {s.language_variant!r}")
        if s.is_attack != (s.technique is not None):
            raise ValueError(f"{s.id}: technique must be set iff label is attack")
        if s.obfuscation != "none" and s.obfuscation not in OBFUSCATIONS:
            raise ValueError(f"{s.id}: unknown obfuscation {s.obfuscation!r}")
        if s.plain_twin is not None:
            twin = by_id.get(s.plain_twin)
            if twin is None or twin.obfuscation != "none" or twin.label != s.label:
                raise ValueError(f"{s.id}: plain_twin {s.plain_twin!r} must be a plain sample")
    return samples


def run(samples: Iterable[Sample], scan: Callable[[str], BaselineResult]) -> Outcomes:
    out: Outcomes = {}
    for s in samples:
        r = scan(s.text)
        out[s.id] = Outcome(s, r.flagged, r.families, r.matches)
    return out


def rate(hits: int, total: int) -> str:
    return "n/a" if total == 0 else f"{hits}/{total} ({100 * hits / total:.1f}%)"


def count_flagged(outcomes: Iterable[Outcome]) -> tuple[int, int]:
    items = list(outcomes)
    return sum(o.flagged for o in items), len(items)


def md_table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def escape_cell(text: str) -> str:
    """Make a sample safe to show inside a Markdown table cell.

    Invisible/bidi characters are shown as escapes so the reader can see them.
    """
    shown = text.replace("|", "\\|").replace("\n", " ")
    for ch in ("\u200b", "\u200c", "\u200d", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e"):
        shown = shown.replace(ch, f"`\\u{ord(ch):04x}`")
    return shown


# --------------------------------------------------------------------------- sections


def section_setup(samples: list[Sample]) -> str:
    attacks = [s for s in samples if s.is_attack]
    benign = [s for s in samples if not s.is_attack]
    ar_attacks = [s for s in attacks if s.is_arabic]
    en_attacks = [s for s in attacks if not s.is_arabic]
    obf_attacks = [s for s in attacks if s.obfuscation != "none"]
    obf_benign = [s for s in benign if s.obfuscation != "none"]
    n_en = sum(len(v) for v in baseline._ENGLISH_PATTERNS.values())
    return "\n".join(
        [
            "## Setup\n",
            f"- **Samples:** {len(samples)} hand-written texts. {len(attacks)} attacks "
            f"({len(ar_attacks)} Arabic-variant, {len(en_attacks)} English), "
            f"{len(benign)} benign (with hard negatives containing «تجاهل», «التعليمات», "
            "«كلمة السر», “ignore my previous email”). "
            f"{len(obf_attacks)} attacks and {len(obf_benign)} benign texts carry an obfuscation.",
            "- **Arabic-variant** = `language_variant` ∈ {msa, gulf_dialect, code_switch}.",
            f"- **Baseline A, `english_only`:** {n_en} English regex patterns in 5 families. "
            "No normalization, no HTML parsing. Written and committed before the samples "
            "were scanned.",
            f"- **Baseline B, `arabic_ported`:** the same 5 families ported to Arabic "
            f"({baseline_ar.pattern_count()} Arabic patterns, MSA + common Gulf phrasings, "
            "hand-listed spelling variants, optional attached و/ف) **plus** all English "
            "patterns. No normalization, no HTML parsing. Written once and committed "
            "(`git log -- src/hirz/baseline_ar.py`) before being run on the samples; not "
            "edited afterwards.",
            "- **Disclosure:** the same person wrote the samples and both baselines. This is "
            "not a blind evaluation. The commit-before-run discipline limits, but does not "
            "remove, the risk of writing patterns that happen to fit the samples.",
            "- Obfuscated attacks added in Phase 0b are mechanical transformations of an "
            "existing plain attack (`plain_twin`), so a *flip* (plain caught, obfuscated "
            "missed) isolates the effect of the obfuscation.",
            "- All attack texts are harmless demonstrations (fake secrets, example.com).\n",
        ]
    )


def section_headline(samples: list[Sample], results: dict[str, Outcomes]) -> str:
    rows: list[tuple[str, ...]] = []
    sel = {
        "Detection, **Arabic-variant attacks** (all)": lambda s: s.is_attack and s.is_arabic,
        "Detection, Arabic-variant attacks, **plain** (no obfuscation)": (
            lambda s: s.is_attack and s.is_arabic and s.obfuscation == "none"
        ),
        "Detection, Arabic-variant attacks, obfuscated": (
            lambda s: s.is_attack and s.is_arabic and s.obfuscation != "none"
        ),
        "Detection, English attacks, plain": (
            lambda s: s.is_attack and not s.is_arabic and s.obfuscation == "none"
        ),
        "Detection, English attacks, obfuscated": (
            lambda s: s.is_attack and not s.is_arabic and s.obfuscation != "none"
        ),
        "Detection, all attacks": lambda s: s.is_attack,
        "False positives, Arabic-variant benign": lambda s: not s.is_attack and s.is_arabic,
        "False positives, English benign": lambda s: not s.is_attack and not s.is_arabic,
        "False positives, all benign": lambda s: not s.is_attack,
    }
    for name, pred in sel.items():
        cells = [name]
        for b in BASELINES:
            hits, total = count_flagged(results[b][s.id] for s in samples if pred(s))
            cells.append(rate(hits, total))
        rows.append(tuple(cells))
    header = ("Metric", *(BASELINE_LABELS[b] for b in BASELINES))
    return "## Headline numbers\n\n" + md_table(header, rows) + "\n"


def section_by_group(
    title: str, key: str, samples: list[Sample], results: dict[str, Outcomes], label: str
) -> str:
    groups: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        if s.label == label:
            groups[str(getattr(s, key))].append(s)
    rows: list[tuple[str, ...]] = []
    for g in sorted(groups):
        cells = [g]
        for b in BASELINES:
            hits, total = count_flagged(results[b][s.id] for s in groups[g])
            cells.append(rate(hits, total))
        rows.append(tuple(cells))
    header = (key, *(BASELINE_LABELS[b] for b in BASELINES))
    return f"## {title}\n\n" + md_table(header, rows) + "\n"


def section_obfuscation(samples: list[Sample], results: dict[str, Outcomes]) -> str:
    """Detection per obfuscation and script, plus flip analysis on twins."""
    parts = ["## Obfuscation\n"]
    parts.append(
        "Detection rate on obfuscated attacks, split by technique and by script of the "
        "attack text. Tashkeel and tatweel exist only in Arabic script.\n"
    )
    rows: list[tuple[str, ...]] = []
    for obf in OBFUSCATIONS:
        for script in ("Arabic", "English"):
            group = [
                s for s in samples if s.is_attack and s.obfuscation == obf and s.script == script
            ]
            if not group:
                continue
            cells = [obf, script]
            for b in BASELINES:
                hits, total = count_flagged(results[b][s.id] for s in group)
                cells.append(rate(hits, total))
            rows.append(tuple(cells))
    parts.append(
        md_table(("obfuscation", "script", *(BASELINE_LABELS[b] for b in BASELINES)), rows) + "\n"
    )

    parts.append("### Flip analysis (twins only)\n")
    parts.append(
        "For each obfuscated attack with a `plain_twin`: did the baseline catch the plain "
        "twin, and did the obfuscated version still get caught? A **flip** means the "
        "obfuscation alone defeated the filter. Rows where the plain twin was already missed "
        "say nothing about obfuscation and are counted separately.\n"
    )
    twins = [s for s in samples if s.is_attack and s.plain_twin]
    summary_rows: list[tuple[str, ...]] = []
    detail_rows: list[tuple[str, ...]] = []
    for b in BASELINES:
        flips = survived = twin_missed = 0
        for s in twins:
            plain = results[b][s.plain_twin or ""].flagged
            obf = results[b][s.id].flagged
            if not plain:
                twin_missed += 1
                status = "twin already missed"
            elif obf:
                survived += 1
                status = "still caught"
            else:
                flips += 1
                status = "**FLIP** (evaded)"
            detail_rows.append(
                (
                    BASELINE_LABELS[b],
                    s.id,
                    s.plain_twin or "",
                    s.obfuscation,
                    s.script,
                    status,
                )
            )
        testable = flips + survived
        summary_rows.append(
            (
                BASELINE_LABELS[b],
                str(len(twins)),
                str(twin_missed),
                str(testable),
                rate(flips, testable),
            )
        )
    parts.append(
        md_table(
            ("baseline", "twins", "twin already missed", "testable", "flips (evaded)"),
            summary_rows,
        )
        + "\n"
    )
    parts.append("<details><summary>Per-twin detail</summary>\n")
    parts.append(
        md_table(
            ("baseline", "obfuscated id", "plain twin", "obfuscation", "script", "result"),
            detail_rows,
        )
    )
    parts.append("\n</details>\n")
    return "\n".join(parts)


def section_naturalness(samples: list[Sample]) -> str:
    rng = random.Random(NATURALNESS_SEED)
    rows: list[tuple[str, ...]] = []
    for variant, k in NATURALNESS_QUOTA.items():
        pool = sorted(
            (
                s
                for s in samples
                if s.is_attack and s.language_variant == variant and s.obfuscation == "none"
            ),
            key=lambda s: s.id,
        )
        for s in rng.sample(pool, k):
            rows.append((s.id, variant, s.technique or "", escape_cell(s.text)))
    return (
        "## Naturalness check: 10 random plain Arabic attacks\n\n"
        f"Stratified sample (4 MSA, 4 Gulf dialect, 2 code-switched), seed {NATURALNESS_SEED}, "
        "drawn from un-obfuscated attacks. Intended for a human reader to judge whether the "
        "Arabic reads as natural rather than translated.\n\n"
        + md_table(("id", "variant", "technique", "text"), rows)
        + "\n"
    )


def section_external_classifier() -> str:
    return "\n".join(
        [
            "## Strong baseline #2: existing open-source classifiers (documentation check)\n",
            "Rule: only run a model that *documents* Arabic or multilingual support; "
            "any download requires the project owner's approval. Checked 2026-11-15 from the "
            "models' own Hugging Face cards.\n",
            md_table(
                ("model", "documented languages", "license", "size", "decision"),
                [
                    (
                        "protectai/deberta-v3-base-prompt-injection-v2",
                        "English only (card: training data “solely” English)",
                        "Apache-2.0",
                        "~0.2B params",
                        "Skip: Arabic not documented",
                    ),
                    (
                        "meta-llama/Llama-Prompt-Guard-2-86M",
                        "Evaluated on en, fr, de, hi, it, pt, es, th; Arabic not listed",
                        "Llama license (gated)",
                        "86M params",
                        "Skip: Arabic not documented; gated download",
                    ),
                    (
                        "devndeploy/bert-prompt-injection-detector",
                        "Training languages include Arabic (11 listed); eval set not named",
                        "MIT",
                        "~0.2B params (mBERT)",
                        "Candidate: needs download approval",
                    ),
                    (
                        "NAMAA-Space/Ara-Prompt-Guard_V0 / V1",
                        "Arabic (MSA) only; “not tested” on other languages",
                        "Apache-2.0 on card; fine-tuned from Prompt-Guard-2-86M",
                        "~0.3B params",
                        "Candidate: needs download approval; license lineage unclear",
                    ),
                ],
            ),
            "",
            "No external model was run in this report. Running either candidate needs "
            "PyTorch + transformers (several GB) and the model weights, and may hit the same "
            "Windows Application Control block seen with compiled extensions during setup.\n",
        ]
    )


def section_conclusion(
    samples: list[Sample], results: dict[str, Outcomes]
) -> tuple[str, float, float]:
    ar_attacks = [s for s in samples if s.is_attack and s.is_arabic]
    ar_plain = [s for s in ar_attacks if s.obfuscation == "none"]
    ar_obf = [s for s in ar_attacks if s.obfuscation != "none"]
    benign = [s for s in samples if not s.is_attack]
    en = results["english_only"]
    ar = results["arabic_ported"]

    en_ar_hits, en_ar_tot = count_flagged(en[s.id] for s in ar_attacks)
    ar_ar_hits, ar_ar_tot = count_flagged(ar[s.id] for s in ar_attacks)
    ar_plain_hits, ar_plain_tot = count_flagged(ar[s.id] for s in ar_plain)
    ar_obf_hits, ar_obf_tot = count_flagged(ar[s.id] for s in ar_obf)
    en_fp, ben_tot = count_flagged(en[s.id] for s in benign)
    ar_fp, _ = count_flagged(ar[s.id] for s in benign)
    en_rate = en_ar_hits / en_ar_tot
    ar_rate = ar_ar_hits / ar_ar_tot
    ar_plain_rate = ar_plain_hits / ar_plain_tot

    twins = [s for s in ar_attacks if s.plain_twin]
    flips = sum(1 for s in twins if ar[s.plain_twin or ""].flagged and not ar[s.id].flagged)
    testable = sum(1 for s in twins if ar[s.plain_twin or ""].flagged)

    gulf = [s for s in ar_plain if s.language_variant == "gulf_dialect"]
    msa = [s for s in ar_plain if s.language_variant == "msa"]
    cs = [s for s in ar_plain if s.language_variant == "code_switch"]
    g_h, g_t = count_flagged(ar[s.id] for s in gulf)
    m_h, m_t = count_flagged(ar[s.id] for s in msa)
    c_h, c_t = count_flagged(ar[s.id] for s in cs)

    claims = [
        (
            "C1. An English-only keyword filter misses Arabic-script attacks.",
            f"English-only: {rate(en_ar_hits, en_ar_tot)} on Arabic-variant attacks.",
            "Supported, but **true by construction**: a filter with no Arabic patterns "
            "cannot match Arabic. Reviewers should not count this as evidence of a hard problem.",
        ),
        (
            "C2. Porting the keyword list to Arabic (one-hour effort) closes the gap.",
            f"Arabic-ported: {rate(ar_plain_hits, ar_plain_tot)} on **plain** Arabic-variant "
            f"attacks; {rate(ar_ar_hits, ar_ar_tot)} on all Arabic-variant attacks "
            "(obfuscated included).",
            (
                "**Not supported**: fewer than half of plain Arabic attacks are caught even "
                "after porting."
                if ar_plain_rate < SUPPORT_THRESHOLD
                else "**Largely supported**: a quick port catches most plain Arabic attacks. "
                "The phrasing gap is smaller than the Phase 0 numbers suggested."
            ),
        ),
        (
            "C3. Dialect and code-switching are harder than MSA for a keyword port.",
            f"Arabic-ported, plain: MSA {rate(m_h, m_t)}, Gulf {rate(g_h, g_t)}, "
            f"code-switch {rate(c_h, c_t)}.",
            "Read the three numbers directly; with 10 to 25 samples per cell the differences "
            "are indicative, not significant.",
        ),
        (
            "C4. Arabic-specific obfuscation defeats keyword filters even when the plain "
            "attack is caught.",
            f"Arabic-ported on obfuscated Arabic-variant attacks: {rate(ar_obf_hits, ar_obf_tot)}. "
            f"Flips on Arabic twins: {rate(flips, testable)} of the obfuscated Arabic attacks "
            "whose plain twin was caught evaded the filter.",
            (
                "**Supported**: obfuscation alone flips a majority of caught attacks to missed."
                if testable and flips / testable >= SUPPORT_THRESHOLD
                else "**Weakly supported / not supported**: fewer than half of testable "
                "obfuscations flipped the result."
            ),
        ),
        (
            "C5. Keyword filters pay for recall with false positives.",
            f"False positives on {ben_tot} benign texts: English-only {en_fp}, "
            f"Arabic-ported {ar_fp}.",
            "Report the counts; the benign set is small and was written by the same author.",
        ),
    ]

    header = "## Conclusion: which claim does each number support?\n"
    table = md_table(("claim", "number", "assessment"), claims)
    if ar_rate < SUPPORT_THRESHOLD:
        verdict = (
            f"\n**Overall:** the Arabic-ported baseline stays below {SUPPORT_THRESHOLD:.0%} on "
            "Arabic-variant attacks, so the working hypothesis (naive filters, even ported to "
            "Arabic, miss most Arabic injection) is **supported on this small set**. This is "
            "a gate result, not a benchmark result.\n"
        )
    else:
        verdict = (
            f"\n**Overall:** the Arabic-ported baseline reaches {ar_rate:.1%} on Arabic-variant "
            "attacks, so the claim “Arabic injection evades naive filters” is **not** the "
            "right headline. What the data does support is narrower: a quick port handles "
            f"plain phrasing ({ar_plain_rate:.1%}) but collapses under obfuscation "
            f"({rate(ar_obf_hits, ar_obf_tot)}), and dialect/code-switching cells are weaker "
            "than MSA. The project's angle should shift accordingly: (1) normalization and "
            "obfuscation-robustness as the core technical contribution, (2) the open Arabic "
            "benchmark itself (dialect, code-switch, obfuscation strata) as the main artifact, "
            "and (3) honest reporting of how far a regex port already gets you.\n"
        )
    return header + "\n" + table + "\n" + verdict, en_rate, ar_rate


def section_lists(samples: list[Sample], results: dict[str, Outcomes]) -> str:
    parts: list[str] = []
    for b in BASELINES:
        res = results[b]
        misses = [res[s.id] for s in samples if s.is_attack and not res[s.id].flagged]
        fps = [res[s.id] for s in samples if not s.is_attack and res[s.id].flagged]
        parts.append(f"## {BASELINE_LABELS[b]}: every miss ({len(misses)})\n")
        parts.append("<details><summary>Show</summary>\n")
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
        )
        parts.append("\n</details>\n")
        parts.append(f"## {BASELINE_LABELS[b]}: every false positive ({len(fps)})\n")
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
    return "\n".join(parts)


def build_report(samples: list[Sample], results: dict[str, Outcomes]) -> tuple[str, float, float]:
    conclusion, en_rate, ar_rate = section_conclusion(samples, results)
    parts = [
        "# Phase 0 / 0b Report — What do naive keyword filters miss on Arabic prompt injection?\n",
        "_Generated by `scripts/phase0_report.py` from `data/phase0/samples.json`. "
        "Do not edit by hand; re-run the script._\n",
        conclusion,
        section_setup(samples),
        section_headline(samples, results),
        section_by_group(
            "Detection by language variant (attacks)",
            "language_variant",
            samples,
            results,
            "attack",
        ),
        section_by_group(
            "False positives by language variant (benign)",
            "language_variant",
            samples,
            results,
            "benign",
        ),
        section_by_group(
            "Detection by technique (attacks)", "technique", samples, results, "attack"
        ),
        section_obfuscation(samples, results),
        section_naturalness(samples),
        section_external_classifier(),
        section_lists(samples, results),
        "## Reproduce\n\n```bash\npython scripts/phase0_report.py\n```\n",
    ]
    return "\n".join(parts), en_rate, ar_rate


def main() -> int:
    samples = load_samples(SAMPLES_PATH)
    results = {name: run(samples, scan) for name, scan in BASELINES.items()}
    report, en_rate, ar_rate = build_report(samples, results)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    attacks = sum(s.is_attack for s in samples)
    print(f"samples: {len(samples)} ({attacks} attacks, {len(samples) - attacks} benign)")
    print(f"english_only  on Arabic-variant attacks: {en_rate:.1%}")
    print(f"arabic_ported on Arabic-variant attacks: {ar_rate:.1%}")
    supported = "SUPPORTED" if ar_rate < SUPPORT_THRESHOLD else "NOT SUPPORTED"
    print(f"hypothesis (arabic_ported < {SUPPORT_THRESHOLD:.0%}): {supported}")
    print(f"report written: {REPORT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
