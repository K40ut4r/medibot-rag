"""Read the source manifest and extract text page by page with PyMuPDF."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf
import yaml

from medibot.schemas import Page, SourceDocument


def load_manifest(path: Path) -> list[SourceDocument]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    docs = [SourceDocument.from_dict(d) for d in data["documents"]]
    ids = [d.id for d in docs]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate document ids in manifest: {sorted(duplicates)}")
    return docs


BOLD = 16  # PyMuPDF span flag
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def _lines(page: pymupdf.Page) -> list[tuple[str, float, bool]]:
    """(text, font size, all bold) for every text line of a page."""
    out = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in line["spans"]).strip()
            size = max(s["size"] for s in spans)
            out.append((text, size, all(s["flags"] & BOLD for s in spans)))
    return out


def body_font_size(pages_lines: list[list[tuple[str, float, bool]]]) -> float:
    """The most common font size, weighted by characters: the size of the running text."""
    sizes: Counter[float] = Counter()
    for lines in pages_lines:
        for text, size, _ in lines:
            sizes[round(size * 2) / 2] += len(text)
    return sizes.most_common(1)[0][0] if sizes else 0.0


def is_heading(text: str, size: float, bold: bool, body: float) -> bool:
    """A short line, printed larger than the running text, or entirely in bold at body size."""
    if not 3 <= len(text) <= 120 or not _LETTER.search(text) or text.endswith((",", ";")):
        return False
    if text[0].islower():  # "days a week": a fragment of an infographic or of a wrapped sentence
        return False
    if size >= body + 1.5:
        return True
    return bold and size >= body - 0.5 and len(text) <= 90 and not text.endswith(".")


def extract_pages(pdf_path: Path, doc_id: str) -> list[Page]:
    """Return the raw text of every page (1-based page numbers, for citations) and its heading lines."""
    with pymupdf.open(pdf_path) as pdf:
        texts = [page.get_text("text") for page in pdf]
        lines = [_lines(page) for page in pdf]
    body = body_font_size(lines)
    pages = []
    for i, (text, page_lines) in enumerate(zip(texts, lines, strict=True)):
        headings = [t for t, size, bold in page_lines if is_heading(t, size, bold, body)]
        if len(headings) > 0.5 * max(len(page_lines), 1):  # posters and slides: everything looks like a title
            headings = []
        pages.append(Page(doc_id=doc_id, page=i + 1, text=text, headings=headings))
    return pages
