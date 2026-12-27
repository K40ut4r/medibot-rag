"""Offline pipeline, step 1: PDFs -> cleaned, chunked passages in data/processed/chunks.jsonl."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from medibot.config import Settings
from medibot.ingestion.chunker import chunk_document
from medibot.ingestion.cleaner import apply_corrections, clean_pages
from medibot.ingestion.loader import extract_pages, load_manifest
from medibot.schemas import Chunk

log = logging.getLogger(__name__)


@dataclass
class IngestionReport:
    documents: int = 0
    pages: int = 0
    chunks: int = 0
    missing: list[str] = field(default_factory=list)
    per_document: dict[str, dict[str, int]] = field(default_factory=dict)


def build_chunks(settings: Settings) -> tuple[list[Chunk], IngestionReport]:
    cfg = settings.ingestion
    report = IngestionReport()
    all_chunks: list[Chunk] = []
    for doc in load_manifest(settings.paths.manifest):
        pdf = settings.paths.raw_dir / doc.file
        if not pdf.exists():
            log.warning("missing PDF for %s: %s", doc.id, pdf)
            report.missing.append(doc.id)
            continue
        pages = clean_pages(extract_pages(pdf, doc.id), doc.text_fixes, cfg.header_footer_ratio)
        pages = apply_corrections(pages, doc.corrections)
        chunks = chunk_document(doc, pages, cfg.chunk_size, cfg.chunk_overlap, cfg.min_chunk_chars)
        report.documents += 1
        report.pages += len(pages)
        report.chunks += len(chunks)
        report.per_document[doc.id] = {"pages": len(pages), "chunks": len(chunks)}
        all_chunks.extend(chunks)
        log.info("%-26s %4d pages -> %4d chunks", doc.id, len(pages), len(chunks))
    return all_chunks, report


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
