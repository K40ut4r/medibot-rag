"""Detect whether a question is in Arabic, French or English.

Arabic is recognised by its script, which is exact. For Latin-script text,
langdetect decides between French and English only; very short or ambiguous
messages ("ok", "et après ?") fall back to the language of the conversation.
"""

from __future__ import annotations

import re

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0  # langdetect is random by default; make it reproducible

SUPPORTED = ("ar", "fr", "en")
NAMES = {"ar": "Arabic", "fr": "French", "en": "English"}
ARABIC_CHAR = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
LATIN_CHAR = re.compile(r"[A-Za-zÀ-ÿ]")
FRENCH_HINTS = re.compile(
    r"\b(le|la|les|des|du|est|une|je|j'|mon|ma|mes|quels?|quelles?|comment|pourquoi|combien|avec|pour|sur|dans|et|ou)\b",
    re.IGNORECASE,
)
FRENCH_ACCENTS = re.compile(r"[éèêëàâçùûôîïœ]", re.IGNORECASE)
ENGLISH_HINTS = re.compile(
    r"\b(the|is|are|was|what|how|why|when|which|who|my|i|you|your|should|can|could|does|do|did|with|for|and|"
    r"or|of|to|in|it|this|that|have|has|get|feel|frequent|often|much|many|about)\b",
    re.IGNORECASE
)


def detect_language(text: str, fallback: str = "en") -> str:
    arabic = len(ARABIC_CHAR.findall(text))
    latin = len(LATIN_CHAR.findall(text))
    if arabic and arabic >= latin * 0.5:
        return "ar"
    if latin < 3:
        return fallback
    fr_hints = len(FRENCH_HINTS.findall(text)) + 2 * len(FRENCH_ACCENTS.findall(text))
    en_hints = len(ENGLISH_HINTS.findall(text))
    # Function words of only one language are a stronger signal than langdetect on short text
    # (it reads "Original question ... What causes frequent headaches?" as French).
    if en_hints >= 2 and fr_hints == 0:
        return "en"
    if fr_hints >= 2 and en_hints == 0:
        return "fr"
    try:
        probs = {p.lang: p.prob for p in detect_langs(text)}
    except LangDetectException:
        probs = {}
    fr = probs.get("fr", 0.0) + 0.15 * fr_hints
    en = probs.get("en", 0.0) + 0.15 * en_hints
    if fr == en == 0.0:
        return fallback
    return "fr" if fr > en else "en"
