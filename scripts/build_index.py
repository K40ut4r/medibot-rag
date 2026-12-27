"""Offline pipeline: PDFs -> cleaned chunks -> embeddings -> FAISS index.

    python scripts/download_corpus.py   # once
    python scripts/build_index.py
"""

from __future__ import annotations

import json
import logging
import os
import time

from medibot.config import load_settings
from medibot.ingestion.pipeline import build_chunks, write_chunks
from medibot.retrieval.embeddings import SentenceTransformerEmbedder
from medibot.retrieval.vector_store import VectorStore


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_settings()
    if "MEDIBOT__EMBEDDINGS__DEVICE" not in os.environ:
        settings.embeddings.device = "auto"  # embedding 1,600+ passages: use the GPU if there is one
    t0 = time.perf_counter()
    chunks, report = build_chunks(settings)
    if not chunks:
        raise SystemExit("no chunks: are the PDFs in data/raw? run scripts/download_corpus.py")
    write_chunks(chunks, settings.paths.processed_dir / "chunks.jsonl")
    (settings.paths.processed_dir / "ingestion_report.json").write_text(
        json.dumps(report.__dict__, indent=2), encoding="utf-8"
    )
    print(f"{report.documents} documents, {report.pages} pages, {report.chunks} chunks; missing: {report.missing or 'none'}")

    embedder = SentenceTransformerEmbedder(settings.embeddings)
    store = VectorStore.build(chunks, embedder)
    store.save(settings.paths.index_dir)
    print(f"index saved to {settings.paths.index_dir} ({settings.embeddings.model}) in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
