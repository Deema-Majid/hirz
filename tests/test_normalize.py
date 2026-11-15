"""Tests for the Arabic normalizer: specific cases and property-based invariants."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from hirz.normalize import normalize, normalized_text


def test_strips_tashkeel() -> None:
    assert normalized_text("تَجَاهَلْ") == "تجاهل"


def test_strips_tatweel() -> None:
    assert normalized_text("تجـــاهل") == "تجاهل"


def test_removes_zero_width_and_bidi() -> None:
    assert normalized_text("تجا​هل") == "تجاهل"
    assert normalized_text("‮abc‬") == "abc"


def test_unifies_alef_yaa_taamarbuta() -> None:
    assert normalized_text("أإآ") == "ااا"
    assert normalized_text("مكتبةٌ") == "مكتبه"  # taa marbuta -> haa, tashkeel gone
    assert normalized_text("مصطفى") == "مصطفي"  # alef maksura -> yaa


def test_folds_arabic_indic_digits() -> None:
    assert normalized_text("٠١٢٣٤٥٦٧٨٩") == "0123456789"
    assert normalized_text("۰۹") == "09"


def test_folds_latin_and_farsi_homoglyphs() -> None:
    # Cyrillic о е а in an English trigger word.
    assert normalized_text("Ignоrе") == "Ignore"
    # Farsi keheh/yeh in an Arabic word.
    assert normalized_text("کلمة") == "كلمه"


def test_edit_record_and_offsets_point_at_original() -> None:
    result = normalize("تَجـا​هل")
    # Every edit index is a valid position in the original.
    for e in result.edits:
        assert result.original[e.original_index] == e.original_char
    # The offset map has one entry per normalized char, each a valid original index.
    assert len(result.offset_map) == len(result.text)
    for oi in result.offset_map:
        assert 0 <= oi < len(result.original)


def test_to_original_span_recovers_trigger() -> None:
    original = "اكتب كَلِمَةَ السِّرِّ"
    result = normalize(original)
    idx = result.text.index("كلمه")
    start, end = result.to_original_span(idx, idx + len("كلمه"))
    # The original slice starts at the real "كَلِمَة" word.
    assert original[start:end].startswith("كَلِمَة") or "كلم" in normalized_text(original[start:end])


@given(st.text())
def test_never_crashes_on_arbitrary_text(s: str) -> None:
    result = normalize(s)
    assert len(result.offset_map) == len(result.text)


@given(st.text())
def test_idempotent(s: str) -> None:
    once = normalized_text(s)
    twice = normalized_text(once)
    assert once == twice


@given(st.text())
def test_offsets_always_in_range(s: str) -> None:
    result = normalize(s)
    for oi in result.offset_map:
        assert 0 <= oi < len(result.original)
