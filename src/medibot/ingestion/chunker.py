"""Split cleaned pages into passages.

Design choices:
- A chunk never crosses a page boundary, so every citation points to one exact page.
- Text is split on paragraphs first, then sentences, and packed up to ``chunk_size``
  characters, so passages end at natural boundaries instead of mid-sentence.
- Consecutive chunks of a page share ``overlap`` characters of trailing sentences,
  so an answer that spans a boundary is still retrievable.
- A chunk never mixes two sections, and it carries the heading of its section
  ("Box 1.2 Key recommendations for underweight individuals"): without it, a passage
  that only makes sense under its heading reads as general advice. The heading
  carries over to the next page until a new one appears.
- Bibliography passages (reference lists) and tables of contents are dropped:
  they match many queries and contain no advice.
"""

from __future__ import annotations

import re

from medibot.schemas import Chunk, Page, SourceDocument

SENTENCE_END = re.compile(r"(?<=[.!?؟;:])\s+")
MAX_HEADING = 150  # a longer run of "heading" lines is a large-print paragraph, not a title
_YEAR_REF = re.compile(r"\b(19|20)\d{2}\s*[;,:.)]")
_AUTHOR = re.compile(r"\b[A-Z][a-zà-ÿ]+,? [A-Z]{1,3}[,.]")
_REF_WORDS = re.compile(r"\b(et al\.?|doi|vol\.|pp\.|ISBN|In press)\b", re.IGNORECASE)


_NUMBERED_HEADING = re.compile(r"(?:^|\s)\d+(?:\.\d+)+\.?\s")


def is_table_of_contents(text: str) -> bool:
    """A list of numbered headings ("6.1. Complications 6.1.1. Eyes 6.1.2. Nerves"), without leader dots."""
    n = len(_NUMBERED_HEADING.findall(text))
    return n >= 5 and len(text) / n < 70


def is_bibliography(text: str) -> bool:
    years = len(_YEAR_REF.findall(text))
    return years >= 4 and (len(_AUTHOR.findall(text)) + len(_REF_WORDS.findall(text))) >= 3


def _merge_short(parts: list[tuple[str, str]], min_chars: int) -> list[tuple[str, str]]:
    """Join a section too short to be a passage with the next one (posters: one question per box).

    The merged part keeps the first heading; the text keeps every line, so nothing is lost.
    """
    merged: list[tuple[str, str]] = []
    carry: tuple[str, str] | None = None
    for heading, body in parts:
        if carry is not None:
            heading, body = carry[0], f"{carry[1]}\n{body}"
            carry = None
        if len(" ".join(body.split())) < min_chars:
            carry = (heading, body)
            continue
        merged.append((heading, body))
    if carry is not None:
        if merged:
            merged[-1] = (merged[-1][0], f"{merged[-1][1]}\n{carry[1]}")
        else:
            merged.append(carry)
    return merged


def sections(page: Page, current: str) -> tuple[list[tuple[str, str]], str]:
    """Split a page into (section heading, body text) parts; returns them and the last heading."""
    headings = set(page.headings)
    parts: list[tuple[str, str]] = []
    body: list[str] = []
    run: list[str] = []

    def close_run() -> None:
        nonlocal current
        if not run:
            return
        title = " ".join(run)
        if len(title) <= MAX_HEADING:
            if not any(line.strip() for line in body):
                current = title
            elif not _only_headings(body):
                parts.append((current, "\n".join(body)))
                body.clear()
                current = title
            # else: a list printed in bold, still under the heading that opened it
        body.extend(run)  # heading lines stay in the text: a bold list item is content too
        run.clear()

    def _only_headings(lines: list[str]) -> bool:
        return all(" ".join(x.split()) in headings for x in lines if x.strip())

    for line in page.text.split("\n"):
        key = " ".join(line.split())
        if key and key in headings:
            run.append(key)
            continue
        close_run()
        body.append(line)
    close_run()
    if any(line.strip() for line in body):
        parts.append((current, "\n".join(body)))
    return parts, current


def _units(text: str, max_len: int) -> list[str]:
    """Paragraphs, with over-long paragraphs broken into sentences (and hard-wrapped as a last resort)."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) <= max_len:
            units.append(para)
            continue
        for sentence in SENTENCE_END.split(para):
            while len(sentence) > max_len:
                cut = sentence.rfind(" ", 0, max_len)
                cut = cut if cut > max_len // 2 else max_len
                units.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                units.append(sentence)
    return units


def _tail(text: str, overlap: int) -> str:
    """The last ``overlap`` characters of text, starting at a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1:] if space != -1 else tail


def split_page(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for unit in _units(text, chunk_size):
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            carry = _tail(current, overlap)
            current = f"{carry} {unit}".strip() if carry and len(carry) + len(unit) < chunk_size else unit
        else:
            current = unit
    if current:
        chunks.append(current)
    return chunks


def chunk_document(
    doc: SourceDocument, pages: list[Page], chunk_size: int = 900, overlap: int = 150, min_chars: int = 80
) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = ""
    for page in pages:
        parts, section = sections(page, section)
        parts = _merge_short(parts, min_chars)
        pieces = [(heading, text) for heading, body in parts for text in split_page(body, chunk_size, overlap)]
        for i, (heading, text) in enumerate(pieces):
            if len(text) < min_chars or is_bibliography(text) or is_table_of_contents(text):
                continue
            chunks.append(
                Chunk(
                    id=f"{doc.id}:p{page.page}:c{i}",
                    doc_id=doc.id,
                    title=doc.title,
                    publisher=doc.publisher,
                    language=doc.language,
                    page=page.page,
                    text=text,
                    topics=list(doc.topics),
                    url=doc.url,
                    year=doc.year,
                    audience=doc.audience,
                    section=heading,
                )
            )
    return chunks
