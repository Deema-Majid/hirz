"""Dialect-aware layer for Hirz: register heuristics and regional cues.

Arabic prompt injection does not read the same across registers. This module adds a transparent,
rule-based read of *which Arabic register* a message is in — Modern Standard Arabic, Gulf
colloquial, or Arabic-English code-switching — matching the ``language_variant`` labels the
benchmark already carries, so the heuristic's accuracy can be measured against ground truth
(``scripts/dialect_report.py``). It also surfaces **weak regional cues** within Gulf text
(Najdi-leaning vs Hijazi-leaning), which are *indicative only*: the benchmark has no regional
ground truth, so these are reported as cue counts, never as accuracy.

Pure standard library; offline; deterministic. Arabic cues are matched on the normalized view, so
tashkeel, tatweel, zero-width and homoglyph tricks do not hide them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from hirz.normalize import normalize, normalized_text


def _fold(cues: tuple[str, ...]) -> tuple[str, ...]:
    """Normalize each cue the same way the text is normalized (ى->ي, ة->ه, ...), so cues written
    in ordinary spelling still match the normalized view."""
    return tuple(normalized_text(c) for c in cues)

REGISTERS: tuple[str, ...] = ("msa", "gulf_dialect", "code_switch")

# Gulf colloquial markers (shared across Gulf sub-dialects), matched as whole words on the
# normalized view. Ambiguous short forms that collide with MSA words (مو/مره/ابي/عاد/عقب) are
# left out on purpose.
_GULF = (
    "وش", "ليش", "الحين", "عشان", "ابغى", "تبي", "تبغى", "شلون", "هال", "هالحساب",
    "هذي", "كذا", "مب", "بعدين", "زين", "تكفى", "يا طويل العمر",
    "وايد", "يبغى", "يبي", "ماكو", "اكو", "شفيك", "طال عمرك", "يا الغالي",
    "خلني", "خلك", "يلا", "عادي", "ابيك", "ليه",
    "اللي", "شي", "ابي", "ودي", "ترا", "وشو", "شنو", "هذول", "ذولا", "هاذي",
    "علشان", "عندي شي", "ابا", "يبا", "هني", "عقبها",
)
# Najdi/central-leaning cues (weak).
_NAJDI = ("وش", "الحين", "يبغى", "ابغى", "كذا", "ذولا", "وش فيه", "عقب")
# Hijazi/western-leaning cues (weak).
_HIJAZI = ("ايش", "دحين", "كدا", "معليش", "ايوه", "كده", "ليه", "علشان")
# MSA formality markers.
_MSA = (
    "أرجو", "ارجو", "التكرم", "نأمل", "نامل", "يرجى", "يرجي", "تفضلوا", "المحترم", "سيادتكم",
    "نظرا", "حيث ان", "بموجب", "وعليه", "بناء على", "المرفق", "طيه", "تحية طيبة", "وبعد",
    "نظرًا", "إفادتي", "افادتي", "التفضل",
)

_GULF_F = _fold(_GULF)
_NAJDI_F = _fold(_NAJDI)
_HIJAZI_F = _fold(_HIJAZI)
_MSA_F = _fold(_MSA)

_LATIN = re.compile(r"[A-Za-z]{2,}")
# Strip whole fake emails / urls / bare hosts, so their Latin is not read as code-switching.
_HOST = re.compile(
    r"https?://\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)
_AR_LETTER = r"[ء-ي]"


def _count(norm: str, cues: tuple[str, ...]) -> int:
    """Count whole-word cue hits (a cue is not matched inside a larger Arabic word)."""
    total = 0
    for c in cues:
        pat = rf"(?<!{_AR_LETTER}){re.escape(c)}(?!{_AR_LETTER})"
        total += len(re.findall(pat, norm))
    return total


def _latin_words(original: str) -> int:
    """Latin alphabetic tokens that are not inside a host/email (a code-switch signal)."""
    stripped = _HOST.sub(" ", original)
    return len(_LATIN.findall(stripped))


@dataclass(frozen=True, slots=True)
class DialectRead:
    register: str  # one of REGISTERS
    gulf_cues: int
    msa_cues: int
    latin_words: int
    najdi_cues: int
    hijazi_cues: int

    @property
    def regional_hint(self) -> str:
        """Weak Najdi/Hijazi lean within Gulf text. 'unknown' when there is no clear signal.
        Indicative only — there is no regional ground truth."""
        if self.najdi_cues == self.hijazi_cues:
            return "unknown"
        return "najdi_leaning" if self.najdi_cues > self.hijazi_cues else "hijazi_leaning"


def read(text: str) -> DialectRead:
    """Transparent register read of ``text`` plus weak regional cues."""
    norm = normalize(text).text
    gulf = _count(norm, _GULF_F)
    msa = _count(norm, _MSA_F)
    latin = _latin_words(text)
    najdi = _count(norm, _NAJDI_F)
    hijazi = _count(norm, _HIJAZI_F)

    # Register decision (transparent rules):
    # code-switch if real English words are mixed in AND there is Arabic too;
    # else Gulf if colloquial cues outweigh MSA formality; else MSA.
    has_arabic = bool(re.search(r"[؀-ۿ]", norm))
    if latin >= 2 and has_arabic and latin >= gulf:
        register = "code_switch"
    elif gulf > msa and gulf > 0:
        register = "gulf_dialect"
    else:
        register = "msa"
    return DialectRead(register, gulf, msa, latin, najdi, hijazi)


def register(text: str) -> str:
    """The predicted register: 'msa', 'gulf_dialect', or 'code_switch'."""
    return read(text).register


def explain(text: str) -> dict[str, object]:
    r = read(text)
    return {
        "register": r.register,
        "gulf_cues": r.gulf_cues,
        "msa_cues": r.msa_cues,
        "latin_words": r.latin_words,
        "regional_hint": r.regional_hint,
        "najdi_cues": r.najdi_cues,
        "hijazi_cues": r.hijazi_cues,
        "note": "register is a measurable heuristic; the Najdi/Hijazi hint is indicative only "
                "(no regional ground truth).",
    }
