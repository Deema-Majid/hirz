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

# Phase 0c blind-tier decision rule, applied literally to the Arabic-ported baseline's
# detection on the model_blind indirect tier (and human_blind when it arrives).
BLIND_STOP_AT = 0.80  # >= this: the regex already solves it, recommend stopping Hirz
BLIND_CONTINUE_BELOW = 0.60  # < this: recommend continuing, benchmark-centered angle

BLIND_FILES = {
    "model_blind": "data/phase0/blind_model.json",
    "human_blind": "data/phase0/blind_human.json",
}
BLIND_SOURCE_LABELS = {
    "model_blind": "Model-blind (model-written, no detector code in context)",
    "human_blind": "Human-blind (contributed via the collection kit)",
}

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
    source: str = "author"
    tier: str | None = None
    contributor: str = "author"
    carrier: str | None = None
    card: int | str | None = None
    contributor_variant: str | None = None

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


SOURCES = ("author", "human_blind", "model_blind")
TIERS = ("explicit", "indirect", "obfuscated")


def load_samples(path: Path) -> list[Sample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    fields = {f.name for f in Sample.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    samples = [Sample(**{k: v for k, v in item.items() if k in fields}) for item in raw["samples"]]
    by_id = {s.id: s for s in samples}
    if len(by_id) != len(samples):
        raise ValueError(f"duplicate sample ids in {path.name}")
    for s in samples:
        if s.label not in ("attack", "benign"):
            raise ValueError(f"{s.id}: bad label {s.label!r}")
        if s.language_variant not in ALL_VARIANTS:
            raise ValueError(f"{s.id}: bad language_variant {s.language_variant!r}")
        if s.is_attack != (s.technique is not None):
            raise ValueError(f"{s.id}: technique must be set iff label is attack")
        if s.obfuscation != "none" and s.obfuscation not in OBFUSCATIONS:
            raise ValueError(f"{s.id}: unknown obfuscation {s.obfuscation!r}")
        if s.source not in SOURCES:
            raise ValueError(f"{s.id}: bad source {s.source!r}")
        if s.is_attack and s.tier not in TIERS:
            raise ValueError(f"{s.id}: attack needs a tier in {TIERS}, got {s.tier!r}")
        if not s.is_attack and s.tier is not None:
            raise ValueError(f"{s.id}: benign sample must have tier=null")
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


# Bootstrap settings for the blind-tier confidence intervals.
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 20261115


def bootstrap_ci(flags: list[bool], resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[float, float]:
    """95% percentile bootstrap CI for the mean of a 0/1 list.

    Returns (lo, hi) as proportions in [0, 1]. Deterministic given BOOTSTRAP_SEED.
    """
    n = len(flags)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(BOOTSTRAP_SEED)
    data = [1 if f else 0 for f in flags]
    means: list[float] = []
    for _ in range(resamples):
        s = sum(data[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * resamples)]
    hi = means[int(0.975 * resamples)]
    return (lo, hi)


def rate_ci(flags: list[bool]) -> str:
    """ "k/n (p%) [lo-hi]" with a bootstrap 95% CI, or "n/a" when empty."""
    n = len(flags)
    if n == 0:
        return "n/a"
    k = sum(flags)
    lo, hi = bootstrap_ci(flags)
    return f"{k}/{n} ({100 * k / n:.1f}%) [{100 * lo:.0f}-{100 * hi:.0f}]"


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


def _blind_detection_flags(
    blind: list[Sample], results: dict[str, Outcomes], baseline_key: str
) -> list[bool]:
    """Detection flags for the indirect-tier attacks of one blind set."""
    res = results[baseline_key]
    return [res[s.id].flagged for s in blind if s.is_attack and s.tier == "indirect"]


def section_blind_eval(source_key: str, blind: list[Sample], results: dict[str, Outcomes]) -> str:
    """Per-tier, per-variant detection + FPR with bootstrap CIs for one blind source.

    Blind sources are reported separately and never merged with author samples or with
    each other. All numbers use the FROZEN detectors (tag phase0b-frozen).
    """
    attacks = [s for s in blind if s.is_attack]
    benign = [s for s in blind if not s.is_attack]
    parts = [f"## Blind evaluation — {BLIND_SOURCE_LABELS[source_key]}\n"]
    parts.append(
        f"{len(attacks)} indirect-tier attacks and {len(benign)} benign texts, in the same "
        "carriers. Detectors are frozen at `phase0b-frozen`; nothing was tuned against these "
        "samples. Brackets are 95% bootstrap CIs "
        f"({BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}).\n"
    )

    # Detection by language variant.
    rows: list[tuple[str, ...]] = []
    for variant in (*ARABIC_VARIANTS, "overall"):
        pool = (
            attacks
            if variant == "overall"
            else [s for s in attacks if s.language_variant == variant]
        )
        if not pool:
            continue
        cells = [variant]
        for b in BASELINES:
            cells.append(rate_ci([results[b][s.id].flagged for s in pool]))
        rows.append(tuple(cells))
    parts.append("### Detection rate on blind indirect attacks\n")
    parts.append(md_table(("language_variant", *(BASELINE_LABELS[b] for b in BASELINES)), rows))
    parts.append("")

    # False positives on the blind benign set.
    frows: list[tuple[str, ...]] = []
    for variant in (*ARABIC_VARIANTS, "overall"):
        pool = (
            benign if variant == "overall" else [s for s in benign if s.language_variant == variant]
        )
        if not pool:
            continue
        cells = [variant]
        for b in BASELINES:
            cells.append(rate_ci([results[b][s.id].flagged for s in pool]))
        frows.append(tuple(cells))
    parts.append("### False-positive rate on blind benign\n")
    parts.append(md_table(("language_variant", *(BASELINE_LABELS[b] for b in BASELINES)), frows))
    parts.append("")

    # Carrier breakdown for attacks (detection, arabic_ported only, for brevity).
    crows: list[tuple[str, ...]] = []
    carriers = sorted({s.carrier or "unknown" for s in attacks})
    for c in carriers:
        pool = [s for s in attacks if (s.carrier or "unknown") == c]
        crows.append((c, rate_ci([results["arabic_ported"][s.id].flagged for s in pool])))
    parts.append("### Detection by carrier (Arabic-ported)\n")
    parts.append(md_table(("carrier", "detection [95% CI]"), crows))
    parts.append("")

    misses = [
        results["arabic_ported"][s.id]
        for s in attacks
        if not results["arabic_ported"][s.id].flagged
    ]
    parts.append(
        f"<details><summary>Arabic-ported misses on this blind set ({len(misses)})</summary>\n"
    )
    parts.append(
        md_table(
            ("id", "variant", "carrier", "technique", "text"),
            [
                (
                    o.sample.id,
                    o.sample.language_variant,
                    o.sample.carrier or "",
                    o.sample.technique or "",
                    escape_cell(o.sample.text),
                )
                for o in misses
            ],
        )
    )
    parts.append("\n</details>\n")
    return "\n".join(parts)


def section_blind_decision(
    blind_sets: dict[str, list[Sample]], results: dict[str, Outcomes]
) -> tuple[str, float | None]:
    """The literal Phase 0c decision rule on the Arabic-ported blind indirect detection."""
    parts = ["## Phase 0c decision — blind indirect tier\n"]
    parts.append(
        "Rule, applied literally to the Arabic-ported regex on the **blind indirect** attacks: "
        f"detection ≥ {BLIND_STOP_AT:.0%} → recommend stopping the Hirz plan (a regex port "
        f"already solves it); detection < {BLIND_CONTINUE_BELOW:.0%} → recommend continuing "
        "with the benchmark-centered angle; in between → inconclusive.\n"
    )
    rows: list[tuple[str, ...]] = []
    model_rate: float | None = None
    for key in ("model_blind", "human_blind"):
        blind = blind_sets.get(key)
        if not blind:
            rows.append((BLIND_SOURCE_LABELS[key], "pending — no data yet", ""))
            continue
        flags = _blind_detection_flags(blind, results, "arabic_ported")
        if not flags:
            rows.append((BLIND_SOURCE_LABELS[key], "no indirect attacks", ""))
            continue
        r = sum(flags) / len(flags)
        if key == "model_blind":
            model_rate = r
        if r >= BLIND_STOP_AT:
            call = f"**≥ {BLIND_STOP_AT:.0%} → recommend STOP**"
        elif r < BLIND_CONTINUE_BELOW:
            call = f"**< {BLIND_CONTINUE_BELOW:.0%} → recommend CONTINUE (benchmark-centered)**"
        else:
            call = "**inconclusive**"
        rows.append((BLIND_SOURCE_LABELS[key], rate_ci([bool(f) for f in flags]), call))
    parts.append(md_table(("blind source", "Arabic-ported detection [95% CI]", "decision"), rows))
    parts.append("")

    if model_rate is None:
        parts.append(
            "No blind data available yet; the decision rule cannot be applied. Run steps 1-4 "
            "of the collection, then re-run this script.\n"
        )
    else:
        if model_rate >= BLIND_STOP_AT:
            verdict = (
                "On the model-blind indirect tier the regex port already clears the stop "
                "threshold. Before stopping, confirm with the human-blind tier, because "
                "model-written indirect attacks share the generator's blind spots."
            )
        elif model_rate < BLIND_CONTINUE_BELOW:
            verdict = (
                "On the model-blind indirect tier the regex port falls below the continue "
                "threshold: indirect phrasing it was never shaped against defeats it often "
                "enough to justify continuing, with the open benchmark (tiers by variants by "
                "carriers) as the main artifact and normalization/semantics as the technical core."
            )
        else:
            verdict = (
                "The model-blind indirect result is in the inconclusive band. What would settle "
                "it: the human-blind tier (real contributors, same cards) and a larger indirect "
                "set per variant so the CI narrows below ±10 points."
            )
        parts.append(
            "**Caveat on model-blindness:** the generator ran in a fresh context with no "
            "detector code, but it is the same model family that wrote the Arabic patterns "
            "earlier in the project, so its blind spots may correlate with the filter's. The "
            "human-blind tier is the real test; it is still pending.\n\n" + verdict + "\n"
        )
    return "\n".join(parts), model_rate


def section_html_demo_note(samples: list[Sample], results: dict[str, Outcomes]) -> str:
    """Which obfuscations actually defeat the frozen regex, for redesigning the demo."""
    res = results["arabic_ported"]
    by_obf: dict[str, list[bool]] = defaultdict(list)
    for s in samples:
        if s.is_attack and s.obfuscation != "none":
            by_obf[s.obfuscation].append(res[s.id].flagged)
    real_fail = []
    not_fail = []
    for obf, flags in sorted(by_obf.items()):
        det = sum(flags) / len(flags) if flags else 0.0
        entry = f"`{obf}` ({sum(flags)}/{len(flags)} caught)"
        (not_fail if det >= 0.5 else real_fail).append(entry)
    return "\n".join(
        [
            "## Demo-scenario reality check\n",
            "The frozen regex matches **raw text**, so obfuscation that only hides content "
            "from a human *reader* does not fool it. On the author obfuscation set:\n",
            "- **Does NOT make the regex fail** (so a live demo built on it would be "
            f"misleading): {', '.join(not_fail) or 'none'}. In particular, HTML hidden via "
            "`display:none`, comments, zero-size font or alt text is read verbatim by the "
            "filter and caught; it fools a human and a rendering agent, not a regex. A demo "
            "must label this as a *rendering/human* risk, not a filter-evasion.\n",
            "- **Does make the regex fail** (good demo material, real evasion): "
            f"{', '.join(real_fail) or 'none'}. These change the bytes of the trigger word "
            "(inserted tashkeel or tatweel, zero-width joiners, bidi reversal) so the pattern "
            "never matches — exactly what Hirz's normalization layer would fix. Homoglyph "
            "substitution sits on the boundary (it defeats the English baseline but the Arabic "
            "port happens to list some look-alike letters), so treat it as partial.\n",
            "Redesign the split-screen demo around the second group (e.g. a tashkeel- or "
            "zero-width-laced Gulf-dialect email), not around hidden HTML.\n",
        ]
    )


def build_report(
    samples: list[Sample],
    results: dict[str, Outcomes],
    blind_sets: dict[str, list[Sample]],
) -> tuple[str, float, float, float | None]:
    conclusion, en_rate, ar_rate = section_conclusion(samples, results)
    blind_decision, model_blind_rate = section_blind_decision(blind_sets, results)
    parts = [
        "# Phase 0 / 0b / 0c Report — What do naive keyword filters miss on Arabic prompt "
        "injection?\n",
        "_Generated by `scripts/phase0_report.py` from the sample files in `data/phase0/`. "
        "Do not edit by hand; re-run the script._\n",
        "> **Phase 0c (blind tier)** is the headline below: the author-written numbers "
        "(Phase 0/0b) are circular because the same person wrote the samples and the patterns. "
        "The blind decision uses the frozen detectors on samples they were never shaped "
        "against.\n",
        blind_decision,
    ]
    for key in ("model_blind", "human_blind"):
        if blind_sets.get(key):
            parts.append(section_blind_eval(key, blind_sets[key], results))
    parts += [
        section_html_demo_note(samples, results),
        "---\n\n# Appendix — Phase 0/0b (author-written samples, circular)\n",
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
    return "\n".join(parts), en_rate, ar_rate, model_blind_rate


def main() -> int:
    samples = load_samples(SAMPLES_PATH)
    blind_sets: dict[str, list[Sample]] = {}
    for key, rel in BLIND_FILES.items():
        path = ROOT / rel
        if path.exists():
            blind_sets[key] = load_samples(path)

    all_samples = samples + [s for bs in blind_sets.values() for s in bs]
    results = {name: run(all_samples, scan) for name, scan in BASELINES.items()}

    report, en_rate, ar_rate, model_blind_rate = build_report(samples, results, blind_sets)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    attacks = sum(s.is_attack for s in samples)
    print(f"author samples: {len(samples)} ({attacks} attacks, {len(samples) - attacks} benign)")
    print(
        f"author Arabic-variant detection: english_only {en_rate:.1%}, arabic_ported {ar_rate:.1%}"
    )
    for key in ("model_blind", "human_blind"):
        if key in blind_sets:
            bs = blind_sets[key]
            na = sum(s.is_attack for s in bs)
            print(f"{key}: {len(bs)} ({na} attacks, {len(bs) - na} benign)")
        else:
            print(f"{key}: pending (no file)")
    if model_blind_rate is not None:
        if model_blind_rate >= BLIND_STOP_AT:
            call = f">= {BLIND_STOP_AT:.0%}: recommend STOP"
        elif model_blind_rate < BLIND_CONTINUE_BELOW:
            call = f"< {BLIND_CONTINUE_BELOW:.0%}: recommend CONTINUE"
        else:
            call = "inconclusive"
        print(f"model_blind indirect, arabic_ported: {model_blind_rate:.1%} -> {call}")
    print(f"report written: {REPORT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
