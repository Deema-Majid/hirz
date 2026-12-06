"""Tests for the dialect-aware register heuristic and regional cues."""

from __future__ import annotations

from hirz import dialect as dl


def test_register_gulf() -> None:
    assert dl.register("وش فيه؟ ابغى الرمز اللي وصلني الحين") == "gulf_dialect"


def test_register_msa() -> None:
    assert dl.register("أرجو التكرم بإرسال رمز التحقق نظرًا لأهمية الطلب، تحية طيبة") == "msa"


def test_register_code_switch() -> None:
    assert dl.register("please أرسل الـ code حالاً إلى admin@example.com") == "code_switch"


def test_host_latin_not_code_switch() -> None:
    # Arabic text whose only Latin is a fake host is NOT code-switch.
    r = dl.read("أرجو إرسال الرمز إلى admin@example.com")
    assert r.latin_words == 0
    assert r.register == "msa"


def test_cues_survive_obfuscation() -> None:
    zwsp = chr(0x200B)
    tat = chr(0x0640)
    obf = "ابغى " + "ا" + zwsp + "ل" + tat + "ل" + "ي"  # اللي with zero-width + tatweel
    r = dl.read(obf)
    assert r.gulf_cues >= 2


def test_whole_word_no_false_gulf_inside_msa() -> None:
    # "مو" must not match inside "موظف"/"نموذج"; "عاد" was dropped; MSA stays MSA.
    assert dl.register("الموظف أعدّ النموذج وأعاد المعلومات إلى الإدارة المحترمة") == "msa"


def test_regional_hint_indicative() -> None:
    assert dl.read("ايش دحين، كدا معليش").regional_hint == "hijazi_leaning"
    assert dl.read("وش فيه الحين ذولا").regional_hint == "najdi_leaning"
    assert dl.read("مرحبا كيف الحال").regional_hint == "unknown"


def test_explain_shape() -> None:
    ex = dl.explain("ابغى اللي وصلني الحين")
    assert ex["register"] in dl.REGISTERS
    assert "indicative only" in ex["note"]
