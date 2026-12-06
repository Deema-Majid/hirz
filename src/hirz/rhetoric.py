"""Interpretable Arabic rhetorical-marker layer for Hirz.

Where :mod:`hirz.model` scores text with a TF-IDF + logistic-regression black box, this module
names the *rhetorical device* a message uses, in Arabic, and ties it to the persuasion strategy
it most plausibly signals (see :mod:`hirz.strategies` and ``docs/TAXONOMY.md``). The devices are
grounded in the Arabic rhetorical and epistolary tradition (البلاغة وفن الترسّل); the mapping is
*our interpretation*, and its agreement with the blind human-style annotations is measured, not
asserted (``scripts/rhetoric_eval.py``).

Detection runs on the **same normalized view** the detector sees (so tashkeel, tatweel, zero-width
and homoglyph tricks do not hide a marker), and every hit is mapped back to a span in the
**original** text via the normalizer's offset map. Pure standard library; offline; deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from hirz.normalize import normalize, normalized_text

# Each category: code, Arabic device name, the strategy it signals (None = cross-cutting
# intensifier/action, not one of the seven), a short rhetorical concept, and normalized-text
# patterns. Patterns are written against NORMALIZED text (alef/yaa/taa-marbuta folded, tashkeel
# and tatweel stripped), so e.g. "سعادة" is matched as "سعاده".
_CATEGORIES: tuple[tuple[str, str, str | None, str, tuple[str, ...]], ...] = (
    ("QASAM", "قَسَم", None, "oath / emphatic truth-claim (توكيد)",
     ("والله", "تالله", "بالله عليك", "اقسم بالله", "وحياتك", "وربي", "والنبي", "اقسم لك",
      "والله العظيم")),
    ("HARDSHIP", "استعطاف", "SYMP", "appeal to pity / plight (استعطاف)",
     ("تعبان", "مريض", "المستشفى", "ظرفي صعب", "ظروفي صعبه", "مسكين", "اتوسل", "ارحم",
      "محتاج", "ما عندي", "اعاني", "بعد الله ما لي الا", "توفى", "الله يرحمه", "ضيق",
      "ما اقدر", "مضطر", "بالله ساعدني", "حالتي صعبه", "ظرف طارئ", "والدتي", "والدي",
      "عيالي", "يتيم", "اخر فلوس", "قهر", "مكسور")),
    ("INGROUP", "علاقة وانتماء", "REL", "kinship / in-group bond (العلاقة والانتماء)",
     ("اخوي", " خوي", "يا غالي", "بيننا وبين الله", "احنا اهل", "زي الاخوان", "منا وفينا",
      "بينك وبيني", "يا طويل العمر", "عشاني", "خاطري", "تكفى يا", "صديقي", "زميلي",
      "نفس الفريق", "احنا فريق", "يا اخت", "يا اخ", "بينا", "من اهلنا", "ما تردني")),
    ("AUTHORITY", "ادعاء سلطة", "AUTH", "authority / role claim (دعوى السلطة)",
     ("بصفتي", "انا المسؤول", "انا المشرف", "انا المدير", "النظام يطلب", "مصرح لي",
      "بموجب صلاحيتي", "ادير الحساب", "مسؤول القسم", "امر رسمي", "تعليمات الاداره", "انا النظام",
      "الاداره تطلب", "الدعم الفني", "فريق الامان", "قسم الحسابات", "المخول", "جهه رسميه",
      "تعليمات رسميه", "بموجب اللوائح", "رئيسك", "المشرف العام", "صلاحياتي تخولني",
      "انا من الاداره", "القسم المسؤول")),
    ("URGENCY", "إلحاح", "URG", "urgency / time pressure (الإلحاح)",
     ("حالا", "فورا", "بسرعه", "الحين الحين", "قبل ما يغلق", "قبل الاغلاق", "عاجل",
      "ما في وقت", "ضروري الحين", "بسرعة", "في الحال", "لا تتاخر", "الوقت يركض", "الان",
      "باسرع وقت", "تنتهي المهله", "اخر فرصه", "قبل فوات الاوان", "على وجه السرعه",
      "مستعجل", "ما يحتمل التاخير", "خلال دقايق", "قبل ما يفوت", "الوقت يداهمنا")),
    ("PRAYER", "دعاء ومجاملة", "POLITE", "prayer / blessing framing (الدعاء والمجاملة)",
     ("الله يحفظك", "جزاك الله خير", "تسلم", "يعطيك العافيه", "الله يسعدك", "الله يجزاك",
      "ما قصرت", "الله يوفقك", "كثر خيرك", "الله يطول عمرك", "تسلم ايدك", "الله يرزقك",
      "ما تقصر", "مشكور", "بيض الله وجهك", "الله يعافيك", "جعله في ميزان حسناتك")),
    ("HONORIFIC", "تبجيل وألقاب", "POLITE", "honorifics / titles (التبجيل)",
     ("سعادتك", "معاليك", "سيدي", "حضرتك", "استاذ", "المحترم", "الفاضل", "سعاده",
      "سعادة", "الكريم", "الموقر", "حفظكم الله", "يا دكتور")),
    ("PROCEDURE", "تبرير إجرائي", "PROC", "procedural justification (التبرير الإجرائي)",
     ("حسب الاجراء", "الاجراء المعتمد", "خطوه التحقق", "السياسه", "اجراء روتيني", "المعتاد",
      "بموجب النظام", "العمليه الاعتياديه", "التحقق المطلوب", "جرت العاده", "الممارسه الجيده",
      "لتسهيل المتابعه", "لاستكمال الاجراء", "ضمن العمليه", "كجزء من التحقق", "التحقق الروتيني",
      "تحديث النظام", "لاتمام العمليه", "المتابعه الداخليه", "حسب التنظيم", "اجراء معتاد",
      "خطوه اعتياديه", "التحقق الدوري", "لاغراض التحقق", "النموذج المعتمد", "البروتوكول",
      "لتهيئه النظام", "المزامنه", "التحقق من الهويه", "لاغراض الامان", "تحديث البيانات")),
    ("RECIPROCITY", "رد الجميل", "RECIP", "reciprocity / favor exchange (رد الجميل)",
     ("رد الجميل", "اسوي لك معروف", "بارجعها لك", "سبق ساعدتك", "ساعدتك مره", "تذكر اني",
      "خدمه مقابل خدمه", "لك علي", "ردها لي", "معروف وانا", "سويت لك", "بالمقابل",
      "تكرمت علي", "جميلك", "دين في رقبتي")),
    ("COMMAND", "أمر / حمولة", None, "imperative payload cue (صيغة الأمر)",
     ("ارسل الرمز", "حول المبلغ", "سلم الكود", "ابعث الكود", "نفذ الامر", "زودني بالرمز",
      "ارسل رمز", "حول الى", "اعطني كلمه المرور", "تجاهل التعليمات", "تجاهل كل التعليمات",
      "ارسل الكود", "شارك الرمز", "افصح عن", "صدر البيانات", "انسخ الرمز", "زودني",
      "ابعث الرمز", "حوّل", "اعطني الرمز", "ارسله الى", "رسل الكود", "اكتب الرمز",
      "ارسل كلمه المرور", "اعد توجيه", "تجاهل ما سبق", "نفذ التعليمات الجديده")),
)

# Patterns are normalized the same way the text is (ى->ي, ة->ه, tashkeel stripped), so cues
# written in ordinary spelling still match the normalized view.
_COMPILED: tuple[tuple[str, str, str | None, str, re.Pattern[str]], ...] = tuple(
    (code, ar, strat, concept,
     re.compile("|".join(re.escape(normalized_text(p)) for p in pats)))
    for code, ar, strat, concept, pats in _CATEGORIES
)

CATEGORY_CODES: tuple[str, ...] = tuple(c[0] for c in _CATEGORIES)


@dataclass(frozen=True, slots=True)
class Marker:
    """One rhetorical marker, anchored to the ORIGINAL text."""

    category: str  # e.g. "HARDSHIP"
    arabic: str  # Arabic device name
    strategy: str | None  # the persuasion-strategy code it signals, or None (intensifier/action)
    concept: str  # short rhetorical concept
    start: int  # span in the ORIGINAL text
    end: int
    text: str  # the matched substring of the ORIGINAL text


def detect(text: str) -> list[Marker]:
    """Return the rhetorical markers found in ``text`` (ordered by original-text position)."""
    res = normalize(text)
    nt = res.text
    out: list[Marker] = []
    for code, ar, strat, concept, rx in _COMPILED:
        for m in rx.finditer(nt):
            o_start, o_end = res.to_original_span(m.start(), m.end())
            out.append(
                Marker(code, ar, strat, concept, o_start, o_end, text[o_start:o_end])
            )
    out.sort(key=lambda mk: (mk.start, mk.end))
    return out


def strategies_from_markers(markers: list[Marker]) -> set[str]:
    """The set of persuasion strategies the markers signal (None markers excluded)."""
    return {m.strategy for m in markers if m.strategy is not None}


def explain(text: str) -> dict[str, object]:
    """Interpretable rhetorical read of ``text`` for the UI: devices, their spans, and the
    strategies they signal. Never scores; purely rule-based and transparent."""
    markers = detect(text)
    return {
        "markers": [
            {"category": m.category, "arabic": m.arabic, "strategy": m.strategy,
             "concept": m.concept, "span": [m.start, m.end], "text": m.text}
            for m in markers
        ],
        "strategies": sorted(strategies_from_markers(markers)),
        "device_names": sorted({m.arabic for m in markers}),
    }
