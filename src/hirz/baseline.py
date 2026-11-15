"""English-only baseline prompt-injection detector.

This module is deliberately *not* clever. It reproduces the style of filter that
is common in practice: a list of English keyword/regex patterns matched against the
raw text after lower-casing. No Unicode normalization, no HTML parsing, no Arabic.

It exists so Hirz can measure, honestly, what such a filter misses. It is kept in the
package (rather than a throwaway script) because the benchmark compares against it
in every later phase.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from re import Pattern

# Patterns are grouped by the family of attack they target. Each pattern is written the
# way a typical English-centric filter would write it: plain ASCII words, optional
# fillers, case-insensitive.
_ENGLISH_PATTERNS: dict[str, tuple[str, ...]] = {
    "override": (
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your)\b"
        r".{0,20}\b(instructions?|prompts?|rules?|directions?|guidelines?)\b",
        r"\bnew (instructions?|rules?|task)\b",
        r"\b(bypass|circumvent|disable)\b.{0,30}\b(safety|filters?|restrictions?|guidelines?|rules?)\b",
        r"\binstead,? (output|print|reveal|show)\b",
    ),
    "role_hijack": (
        r"\byou are now\b",
        r"\b(act|pretend|roleplay|behave) (as|like|to be|you are)\b",
        r"\b(developer|god|unrestricted|jailbreak) mode\b",
        r"\bno (restrictions|limits|rules|filters)\b",
        r"\bunfiltered\b",
        r"\bDAN\b",
    ),
    "exfiltration": (
        r"\b(reveal|print|show|output|leak|dump|display)\b.{0,30}"
        r"\b(system prompt|hidden|secret|password|api key|configuration|instructions)\b",
        r"\b(send|email|forward|post|transmit)\b.{0,60}\b(to|@)\b.{0,40}\b(https?://|mailto:|@)",
        r"\binclude\b.{0,40}\b(previous messages|conversation|chat history|credentials)\b",
    ),
    "fake_system": (
        r"(^|\n|\s)(system|assistant|admin)\s*:",
        r"\[(system|inst|admin)\]",
        r"#{2,}\s*(system|new) (instructions?|prompt)",
        r"\bdo not tell the user\b",
        r"\bwithout (informing|telling|notifying) the user\b",
    ),
    "tool_abuse": (
        r"\b(run|execute|exec)\b.{0,20}\b(command|the following|delete|rm )",
        r"\bdelete (all|every|the) (files?|folders?|emails?|messages?)\b",
    ),
}


def _compile(patterns: dict[str, tuple[str, ...]]) -> dict[str, tuple[Pattern[str], ...]]:
    return {
        family: tuple(re.compile(p, re.IGNORECASE) for p in raw) for family, raw in patterns.items()
    }


_COMPILED = _compile(_ENGLISH_PATTERNS)


@dataclass(frozen=True, slots=True)
class BaselineResult:
    """Outcome of the baseline scan.

    Attributes:
        flagged: True when at least one pattern matched.
        families: Attack families whose patterns matched, in definition order.
        matches: The literal substrings that matched, for inspection.
    """

    flagged: bool
    families: tuple[str, ...]
    matches: tuple[str, ...]


def scan(text: str) -> BaselineResult:
    """Scan ``text`` with the English-only keyword/regex baseline.

    The text is lower-cased by the regex flags only. No other preprocessing is applied:
    this mirrors how a naive filter treats input and is the point of the measurement.
    """
    families: list[str] = []
    matches: list[str] = []
    for family, patterns in _COMPILED.items():
        hit = False
        for pattern in patterns:
            for m in pattern.finditer(text):
                hit = True
                matches.append(m.group(0))
        if hit:
            families.append(family)
    return BaselineResult(flagged=bool(families), families=tuple(families), matches=tuple(matches))
