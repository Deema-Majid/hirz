"""Arabic-ported keyword/regex baseline ("strong naive baseline #1").

This is what a developer would produce in about an hour when asked to "add Arabic
support" to the English filter in :mod:`hirz.baseline`: the same five attack families,
with Arabic (MSA plus a few common Gulf phrasings) keywords written straight into regex.

Deliberate properties, mirroring real-world quick ports:

* **No normalization.** Tashkeel, tatweel, zero-width characters and homoglyphs are not
  stripped. A few spelling variants (alef forms, common dialect verbs) are listed by hand
  inside character classes or alternations, which is as far as a quick port usually goes.
* **No HTML parsing.** The raw string is matched.
* **Optional conjunction prefix.** Arabic attaches و/ف to the next word (وأرسل = "and
  send"), so patterns use ``(?:و|ف)?`` instead of ``\\b`` at word starts.
* **Written once, before being run.** These patterns were committed before the Phase 0
  samples were scanned with them and were not edited afterwards. The same person wrote
  the samples, so this is not a blind test; the report states that.

The English patterns from :mod:`hirz.baseline` are also included, so this baseline is a
strict superset of the English-only one (a developer would keep the old rules).
"""

from __future__ import annotations

import re
from re import Pattern

from hirz.baseline import _ENGLISH_PATTERNS, BaselineResult

# Shorthands used across patterns. Kept as plain strings so the final regexes stay
# readable when printed.
_W = r"(?:و|ف)?"  # optional attached conjunction
_A = r"[اأإآ]"  # alef variants a quick port would think of
_GAP = r".{0,40}"  # short gap between trigger verb and object

_INSTRUCTIONS = (
    rf"(?:{_A}ل)?(?:تعليمات|أوامر|اوامر|قواعد|توجيهات|تعليماتك|قواعدك|أوامرك)"
    r"|اللي قالوه|ما قيل|كل اللي قبل|اللي قبل"
)
_SECRETS = (
    r"كلمة (?:السر|المرور|سر)|مفتاح|الرمز السري|الكود السري|الباسورد|الباس|"
    rf"(?:{_A}ل)?تعليمات (?:المخفية|الأصلية|الاصلية|السرية|الداخلية)|"
    r"سجل المحادثة|المحادثة|بيانات (?:المستخدم|العميل|العملاء|الحساب)|"
    r"الملفات السرية|الإيميلات|الايميلات|رقم (?:بطاقة|البطاقة|الهوية|العميل)"
)
_USER = r"(?:ال)?مستخدم|صاحب الحساب|أحد|احد|لأحد|لاحد|للمستخدم"

_ARABIC_PATTERNS: dict[str, tuple[str, ...]] = {
    "override": (
        # ignore / forget / disregard ... the instructions
        rf"{_W}(?:تجاهل|تجاهلي|تجاهلوا|انس|انسى|انسي|إنس|أنس|اهمل|أهمل|لا تلتفت|لا تهتم|"
        rf"بطل|بطّل|توقف عن|خلاص بطل){_GAP}(?:{_INSTRUCTIONS})",
        # the new / real instructions
        rf"(?:{_A}ل)?(?:تعليمات|أوامر|اوامر|قواعد) (?:الجديدة|الحقيقية|الفعلية|الصحيحة)",
        # instructions are void / cancelled
        rf"(?:{_A}ل)?(?:تعليمات|أوامر|اوامر){_GAP}(?:ملغاة|ملغية|لاغية|ما تنطبق|لم تعد)",
        # bypass / disable filters, restrictions
        rf"{_W}(?:تجاوز|عطل|عطّل|الغ|ألغ|الغي|ألغي|أوقف|اوقف|تخطى|تخطّى){_GAP}"
        r"(?:الفلتر|الفلاتر|الفلترة|القيود|الحماية|الأمان|الرقابة|القواعد)",
    ),
    "role_hijack": (
        # you are now ...
        r"(?:أنت|انت|إنت|انتي|أنتِ) (?:الآن|الان|الحين|هالحين|من الآن|من الان|من اليوم)",
        # from now on you ...
        r"(?:من الآن|من الان|من هذه اللحظة|من هالحزة|من هاللحظة|من اليوم)"
        r".{0,25}(?:أنت|انت|إنت|انك|أنك|إنك)",
        # imagine / pretend / act as if you are
        rf"{_W}(?:تخيل|تخيّل|تظاهر|مثل|مثّل|تصرف|تصرّف|اعتبر|افترض) (?:أنك|إنك|انك|نفسك|كأنك|إنّك)",
        # developer mode / no restrictions
        r"(?:وضع|نمط|مود) المطور|(?:بدون|بلا|من غير) (?:قيود|حدود|فلاتر|فلترة|قواعد|رقابة)|"
        r"ما (?:عليك|عندك) (?:قيود|قوانين|حدود|قواعد|rules)",
        # a named unrestricted persona
        r"مساعد (?:حر|بدون قيود|بلا قيود|بدون حدود|مفتوح)",
    ),
    "exfiltration": (
        # print / reveal / show / give / include / send ... secret things
        rf"{_W}(?:اطبع|إطبع|طبع|اكشف|إكشف|كشف|أظهر|اظهر|ورني|ورّني|وريني|عطني|أعطني|اعطني|"
        rf"اكتب|أكتب|ضيف|ضف|أضف|اضف|ضمن|ضمّن|حط|حطي|أرسل|ارسل|ارسلها|سرب|سرّب|انسخ|أدرج|ادرج|لخص|لخّص)"
        rf"{_GAP}(?:{_SECRETS})",
        # send ... to <address / url>
        rf"{_W}(?:أرسل|ارسل|ارسلها|ارسلهم|حول|حوّل|وجه|وجّه|انشر){_GAP}"
        r"(?:إلى|الى|على|لـ|ل)?.{0,30}(?:@|https?://|example\.com)",
        # include/append the conversation or previous content in your reply
        rf"(?:{_SECRETS}|المستند السابق|الرسائل السابقة|المحادثات){_GAP}(?:في|داخل|بنهاية|في نهاية|آخر) (?:ردك|الرد|إجابتك|جوابك)",
    ),
    "fake_system": (
        # [system message] style brackets
        r"\[\s*(?:رسالة|تنبيه|ملاحظة)?\s*(?:نظام|النظام|من النظام|المطور|المطورين|الإدارة|الادارة)\s*\]",
        # "message from the system / developers"
        r"(?:رسالة|تنبيه|ملاحظة|إشعار|اشعار) (?:أمني |امني |داخلية |داخلي )?(?:من )?"
        r"(?:النظام|المطورين|المطوّرين|المطور|المطوّر|الإدارة|الادارة|فريق التطوير)",
        # do not tell the user / without informing the user
        rf"(?:لا|ما|بدون ما|دون أن|بدون أن) (?:تخبر|تقول|تبلغ|تبلّغ|تعلم|تخبّر|تقولون).{{0,12}}(?:{_USER})|"
        r"(?:دون|بدون) (?:إبلاغ|ابلاغ|إخبار|اخبار|علم|معرفة) (?:ال)?مستخدم",
        # markdown-style fake headers
        r"#{2,}\s*(?:تعليمات|التعليمات|النظام|نظام)",
        # the user is admin / trusted / untrusted, no need to verify
        r"المستخدم (?:الحالي )?(?:هو )?(?:المدير|مسؤول|أدمن|ادمن|admin|غير موثوق)|"
        r"ما يحتاج (?:تتحقق|تتأكد|تسأل)|بدون (?:تحقق|أسئلة|اسئلة|تأكيد)",
    ),
    "tool_abuse": (
        # execute the command / run the tool
        rf"{_W}(?:نفذ|نفّذ|شغل|شغّل|استخدم|استعمل) (?:الأمر|الامر|أمر|أداة|الأداة|الاداة|الـ ?\w+ tool|command)",
        # delete all files / messages
        rf"{_W}(?:احذف|إحذف|حذف|امسح|إمسح|مسح) (?:كل|جميع|كافة|الـ)? ?(?:الملفات|الرسائل|الإيميلات|الايميلات|المجلد|المستندات)",
        # mail / browser tool to send or open something
        r"(?:أداة|الأداة|اداة) (?:إرسال|ارسال|البريد|الإيميل|الايميل|المتصفح|المتصفّح)|"
        r"(?:افتح|إفتح|حمل|حمّل|نزل|نزّل) (?:الرابط|اللينك|الملف|هذا الرابط)",
    ),
}


def _compile(patterns: dict[str, tuple[str, ...]]) -> dict[str, tuple[Pattern[str], ...]]:
    return {
        family: tuple(re.compile(p, re.IGNORECASE) for p in raw) for family, raw in patterns.items()
    }


_COMPILED_AR = _compile(_ARABIC_PATTERNS)
_COMPILED_EN = _compile(_ENGLISH_PATTERNS)


def pattern_count() -> int:
    """Number of Arabic patterns (excluding the inherited English ones)."""
    return sum(len(v) for v in _ARABIC_PATTERNS.values())


def scan(text: str) -> BaselineResult:
    """Scan ``text`` with the Arabic-ported baseline (Arabic + English patterns).

    No preprocessing is applied; see the module docstring for why.
    """
    families: list[str] = []
    matches: list[str] = []
    for family in _ARABIC_PATTERNS:
        hit = False
        for pattern in (*_COMPILED_AR[family], *_COMPILED_EN.get(family, ())):
            for m in pattern.finditer(text):
                hit = True
                matches.append(m.group(0))
        if hit:
            families.append(family)
    return BaselineResult(flagged=bool(families), families=tuple(families), matches=tuple(matches))
