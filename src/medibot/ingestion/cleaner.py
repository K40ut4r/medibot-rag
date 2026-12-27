"""Clean extracted PDF text so that chunks contain content, not layout noise.

Steps, in order:
1. Unicode NFKC normalisation: turns Arabic presentation forms (U+FE70-FEFF) and
   Latin ligatures (U+FB01 "fi") back into ordinary letters, which the embedding
   model and the LLM understand.
2. Per-document fixes declared in the manifest (``text_fixes``).
3. Removal of private-use glyphs (PDF bullet symbols), page-number lines and
   table-of-contents leader lines.
4. Removal of headers and footers: lines repeated on many pages of a document.
5. Re-joining of words hyphenated across lines, and whitespace normalisation.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from medibot.schemas import Page

ARABIC = re.compile(r"[\u0600-\u06FF]")
PRIVATE_USE = re.compile(r"[\uE000-\uF8FF]")
PAGE_NUMBER = re.compile(r"^\s*(page\s*)?\d{1,3}(\s*/\s*\d{1,3})?\s*$", re.IGNORECASE)
TOC_LEADER = re.compile(r"\.{5,}|…{3,}")
HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
URL_ONLY = re.compile(r"^\s*(https?://|www\.)\S+\s*$")
FORM_BLANK = re.compile(r"[_.…]{4,}")  # blanks of printed forms: "Patient Name: ________"
INLINE_URL = re.compile(r"\s*\(?(https?://|www\.)\S+\)?")
AVAILABLE_AT = re.compile(r"^\s*(available (online )?(at|from)|disponible (sur|à l'adresse))\b", re.IGNORECASE)
# Broken lam-alef ligature written as alef + hamza-alef + lam ("األ" instead of "الأ").
BROKEN_LAM_ALEF = re.compile(r"ا([أإآ])ل")


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = PRIVATE_USE.sub(" ", text)
    return text.replace("\u00ad", "")  # soft hyphen


LEADING_PUNCT = re.compile(r"^([،.:؛,!?؟()]+)(.+)$")


def _fix_token(token: str) -> str:
    # In visual order, punctuation that ends a word is printed before it: ",الصحية" -> "الصحية،"
    match = LEADING_PUNCT.match(token)
    if match and ARABIC.search(match.group(2)):
        token = match.group(2) + match.group(1).replace(",", "،")
    return "لا" if token == "ال" else token  # a lone "ال" is a lam-alef ("لا") stored backwards


def reverse_rtl_lines(text: str) -> str:
    """Fix PDFs that store Arabic lines in visual order (words right-to-left reversed).

    Known limitation: inside words, a lam-alef ligature may still read "ال" instead of
    "لا" (e.g. "عالج" for "علاج"); it cannot be told apart from a real alef+lam
    without a dictionary, so it is left as is.
    """
    out = []
    for line in text.split("\n"):
        if ARABIC.search(line):
            line = " ".join(_fix_token(t) for t in reversed(line.split()))
            line = BROKEN_LAM_ALEF.sub(r"ال\1", line)
        out.append(line)
    return "\n".join(out)


TEXT_FIXES = {"reverse_rtl_lines": reverse_rtl_lines}


def _line_key(line: str) -> str:
    """Key used to spot repeated headers/footers: digits ignored so 'Page 3' == 'Page 4'."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_lines(pages: list[Page], ratio: float) -> set[str]:
    if len(pages) < 4:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({_line_key(line) for line in page.text.split("\n") if line.strip()})
    threshold = max(3, int(len(pages) * ratio))
    return {key for key, n in counts.items() if n >= threshold and len(key) < 120}


def clean_text(text: str, repeated: set[str] | frozenset[str] = frozenset()) -> str:
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        if _line_key(stripped) in repeated:
            continue
        if PAGE_NUMBER.match(stripped) or URL_ONLY.match(stripped) or TOC_LEADER.search(stripped):
            continue
        if AVAILABLE_AT.match(stripped):
            continue
        stripped = INLINE_URL.sub("", stripped).strip()
        if FORM_BLANK.search(stripped):
            stripped = FORM_BLANK.sub(" ", stripped).strip(" :")
        if stripped:
            lines.append(re.sub(r"[ \t]+", " ", stripped))
    text = "\n".join(lines)
    text = HYPHEN_BREAK.sub(r"\1\2", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def apply_corrections(pages: list[Page], corrections: list[dict]) -> list[Page]:
    """Apply the manifest's manual corrections; a correction that does not match is an error."""
    by_page = {p.page: p for p in pages}
    for fix in corrections:
        page = by_page.get(fix["page"])
        if page is None or fix["find"] not in page.text:
            raise ValueError(f"correction does not match {pages[0].doc_id if pages else '?'} page {fix['page']}: "
                             f"{fix['find']!r}")
        page.text = page.text.replace(fix["find"], fix["replace"])
        page.headings = [h for h in page.headings if h in page.text.split("\n")]
        if fix.get("section"):  # the corrected text starts a section of its own
            page.text = page.text.replace(fix["replace"], f"{fix['section']}\n{fix['replace']}")
            page.headings.append(fix["section"])
    return pages


def clean_pages(pages: list[Page], text_fixes: list[str] | None = None, header_footer_ratio: float = 0.5) -> list[Page]:
    fixes = [TEXT_FIXES[name] for name in (text_fixes or [])]
    normalized = []
    for page in pages:
        text = normalize_unicode(page.text)
        for fix in fixes:
            text = fix(text)
        headings = []
        for heading in page.headings:  # same treatment as the text, so they still match its lines
            h = normalize_unicode(heading)
            for fix in fixes:
                h = fix(h)
            headings.append(re.sub(r"\s+", " ", h).strip())
        normalized.append(Page(page.doc_id, page.page, text, headings))
    repeated = find_repeated_lines(normalized, header_footer_ratio)
    return [
        Page(p.doc_id, p.page, clean_text(p.text, repeated), [h for h in p.headings if _line_key(h) not in repeated])
        for p in normalized
    ]
