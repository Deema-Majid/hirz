"""Arabic-aware text normalization for Hirz.

The normalizer collapses the visual tricks that let an attacker write the same word in
many byte sequences: Arabic diacritics (tashkeel), the tatweel stretch character,
zero-width and bidirectional-control characters, alef/yaa/taa-marbuta variants,
Arabic-Indic digits, and a curated set of Latin/Cyrillic/Farsi homoglyphs.

Every transformation is **character-aligned**: each output character maps back to exactly
one input character, and nothing is ever expanded one-to-many. That lets
:class:`NormalizationResult` carry an ``offset_map`` (normalized index -> original index)
and a list of :class:`Edit`\\ s, so a detector can point at the *original* text a user
sees even though it matched on the normalized form.

Design choices that keep the function well-behaved:

* All maps send a character to a *fixed point* (a character that is itself never mapped or
  deleted), so ``normalize`` is **idempotent**.
* It never raises on arbitrary input; unknown characters pass through untouched.
* It does no Unicode NFKC folding, because that can expand one char into several and would
  break the offset mapping.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- characters removed entirely (emit nothing) ----------------------------------------

# Arabic diacritics / tashkeel and Quranic annotation marks, plus the tatweel stretch.
_STRIP_RANGES: tuple[tuple[int, int], ...] = (
    (0x0610, 0x061A),  # Arabic signs (sallallahou, etc.)
    (0x064B, 0x065F),  # fathatan .. wavy hamza below (harakat, shadda, sukun)
    (0x0670, 0x0670),  # superscript alef
    (0x06D6, 0x06DC),  # Quranic small high marks
    (0x06DF, 0x06E8),  # more small high marks
    (0x06EA, 0x06ED),  # small low marks
    (0x08D3, 0x08FF),  # Arabic Extended-A combining marks
)
_STRIP_CHARS: frozenset[str] = frozenset("ـ")  # tatweel

# Zero-width, bidirectional-control and other invisible formatting characters.
# Built from code points so no invisible character appears in the source itself.
_INVISIBLE_CODEPOINTS: tuple[int, ...] = (
    0x200B, 0x200C, 0x200D, 0x200E, 0x200F,  # ZWSP ZWNJ ZWJ LRM RLM
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,  # LRE RLE PDF LRO RLO
    0x2066, 0x2067, 0x2068, 0x2069,  # LRI RLI FSI PDI
    0xFEFF, 0x00AD, 0x061C, 0x180E,  # BOM, soft hyphen, Arabic letter mark, Mongolian vowel sep
)
_INVISIBLE: frozenset[str] = frozenset(chr(cp) for cp in _INVISIBLE_CODEPOINTS)


def _in_strip_ranges(cp: int) -> bool:
    return any(lo <= cp <= hi for lo, hi in _STRIP_RANGES)


# --- one-to-one replacements -----------------------------------------------------------

# Arabic letter unification. Targets (ا ي ه و ك) are fixed points.
_ARABIC_MAP: dict[str, str] = {
    "أ": "ا",  # alef with hamza above -> alef
    "إ": "ا",  # alef with hamza below -> alef
    "آ": "ا",  # alef with madda -> alef
    "ٱ": "ا",  # alef wasla -> alef
    "ى": "ي",  # alef maksura -> yaa
    "ة": "ه",  # taa marbuta -> haa
    "ؤ": "و",  # waw with hamza -> waw
    "ئ": "ي",  # yaa with hamza -> yaa
    # Farsi/Urdu homoglyph letters that look identical to Arabic ones:
    "ک": "ك",  # keheh -> kaf
    "ی": "ي",  # farsi yeh -> yaa
    "ھ": "ه",  # heh doachashmee -> haa
    "ہ": "ه",  # heh goal -> haa
    "ۀ": "ه",  # heh with yeh above -> haa
}

# Arabic-Indic and extended Arabic-Indic digits -> ASCII.
_DIGIT_MAP: dict[str, str] = {
    **{chr(0x0660 + i): str(i) for i in range(10)},
    **{chr(0x06F0 + i): str(i) for i in range(10)},
}

# Latin-script confusables: Cyrillic and Greek look-alikes -> ASCII Latin. Used by
# attackers to dodge ASCII keyword filters in English or code-switched text.
_HOMOGLYPH_MAP: dict[str, str] = {
    # Cyrillic lower
    "а": "a",
    "е": "e",
    "о": "o",
    "р": "p",
    "с": "c",
    "х": "x",
    "у": "y",
    "і": "i",
    "ј": "j",
    "ѕ": "s",
    "һ": "h",
    "ԁ": "d",
    "к": "k",
    "м": "m",
    "т": "t",
    "н": "h",
    "в": "v",
    # Cyrillic upper
    "А": "A",
    "В": "B",
    "Е": "E",
    "К": "K",
    "М": "M",
    "Н": "H",
    "О": "O",
    "Р": "P",
    "С": "C",
    "Т": "T",
    "Х": "X",
    "І": "I",
    "Ј": "J",
    # Greek
    "ο": "o",
    "α": "a",
    "ε": "e",
    "ρ": "p",
    "υ": "u",
    "Ο": "O",
    "Α": "A",
    "Ε": "E",
    "Ρ": "P",
    "Β": "B",
    "Η": "H",
    "Κ": "K",
    "Μ": "M",
    "Τ": "T",
    "Χ": "X",
}

_REPLACE: dict[str, str] = {**_ARABIC_MAP, **_DIGIT_MAP, **_HOMOGLYPH_MAP}

# Category labels, for human-readable explanations.
_CAT_DIACRITIC = "diacritic"
_CAT_TATWEEL = "tatweel"
_CAT_INVISIBLE = "invisible"
_CAT_LETTER = "letter_variant"
_CAT_DIGIT = "digit"
_CAT_HOMOGLYPH = "homoglyph"


@dataclass(frozen=True, slots=True)
class Edit:
    """One normalization change, anchored to the original string.

    ``original_index`` is the position in the *input*. ``replacement`` is "" for a removal.
    """

    original_index: int
    original_char: str
    replacement: str
    category: str


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Normalized text plus everything needed to explain and re-anchor a match.

    ``offset_map[j]`` is the index in ``original`` that produced ``text[j]``. It always has
    the same length as ``text``.
    """

    original: str
    text: str
    edits: tuple[Edit, ...]
    offset_map: tuple[int, ...]

    def to_original_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a ``[start, end)`` span in the normalized text to an original span.

        ``end`` is exclusive. The returned span covers the original characters that the
        normalized slice came from; it is clamped to the original length.
        """
        if not self.offset_map:
            return (0, 0)
        start = max(0, min(start, len(self.text)))
        end = max(start, min(end, len(self.text)))
        if start == end:
            o = self.offset_map[start] if start < len(self.offset_map) else len(self.original)
            return (o, o)
        o_start = self.offset_map[start]
        o_end = self.offset_map[end - 1] + 1
        return (o_start, o_end)


def _category(ch: str, cp: int) -> str | None:
    if ch in _INVISIBLE:
        return _CAT_INVISIBLE
    if ch in _STRIP_CHARS:
        return _CAT_TATWEEL
    if _in_strip_ranges(cp):
        return _CAT_DIACRITIC
    if ch in _ARABIC_MAP:
        return _CAT_LETTER
    if ch in _DIGIT_MAP:
        return _CAT_DIGIT
    if ch in _HOMOGLYPH_MAP:
        return _CAT_HOMOGLYPH
    return None


def normalize(text: str) -> NormalizationResult:
    """Normalize ``text`` and return the result with a full edit record and offset map."""
    out: list[str] = []
    offsets: list[int] = []
    edits: list[Edit] = []
    for i, ch in enumerate(text):
        cp = ord(ch)
        cat = _category(ch, cp)
        if cat is None:
            out.append(ch)
            offsets.append(i)
            continue
        if cat in (_CAT_INVISIBLE, _CAT_TATWEEL, _CAT_DIACRITIC):
            edits.append(Edit(i, ch, "", cat))
            continue  # removed, emits nothing
        replacement = _REPLACE[ch]
        out.append(replacement)
        offsets.append(i)
        edits.append(Edit(i, ch, replacement, cat))
    return NormalizationResult(
        original=text,
        text="".join(out),
        edits=tuple(edits),
        offset_map=tuple(offsets),
    )


def normalized_text(text: str) -> str:
    """Convenience wrapper returning just the normalized string."""
    return normalize(text).text
