"""Rebuild the knowledge base on a server that has none (the public deployment).

The source PDFs are not redistributed, and neither is their text. The repository
holds only `deploy/vectors/`:

    index.faiss     the passage vectors, computed locally with bge-m3
    passages.json   for each vector: passage id and a hash of the passage text,
                    plus the SHA-256 of every source PDF

On first start the server downloads each PDF from its official address (the
`url` in data/sources.yaml), checks it is the same file, rebuilds the passages
with the same ingestion code, and pairs every passage with its vector by id and
text hash. A passage whose text does not match is left out, never paired with
the wrong vector.

    python scripts/export_vectors.py     # after scripts/build_index.py, before committing
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from collections.abc import Callable
from pathlib import Path

import faiss
import numpy as np

from medibot.config import PROJECT_ROOT, Settings
from medibot.ingestion.pipeline import build_chunks, write_chunks
from medibot.schemas import Chunk

log = logging.getLogger(__name__)
VECTORS_DIR = PROJECT_ROOT / "deploy" / "vectors"
USER_AGENT = "Mozilla/5.0 (MediBot corpus downloader)"


def text_hash(chunk: Chunk) -> str:
    return hashlib.sha256(chunk.search_text.encode("utf-8")).hexdigest()[:16]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_vectors(settings: Settings, target: Path = VECTORS_DIR) -> dict:
    """Write deploy/vectors/ from the local index (artifacts/vector_store)."""
    from medibot.ingestion.loader import load_manifest
    from medibot.ingestion.pipeline import read_chunks

    index_dir = settings.paths.index_dir
    chunks = read_chunks(index_dir / "chunks.jsonl")
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    files = {}
    for doc in load_manifest(settings.paths.manifest):
        pdf = settings.paths.raw_dir / doc.file
        if pdf.exists():
            files[doc.id] = file_hash(pdf)
    target.mkdir(parents=True, exist_ok=True)
    data = {
        "embedding_model": meta["embedding_model"],
        "count": len(chunks),
        "files": files,
        "passages": [[c.id, text_hash(c)] for c in chunks],
    }
    (target / "passages.json").write_text(json.dumps(data, indent=0), encoding="utf-8")
    (target / "index.faiss").write_bytes((index_dir / "index.faiss").read_bytes())
    return data


def _download(url: str, target: Path, expected: str | None, timeout: int = 120) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF"):
        raise ValueError("the response is not a PDF")
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("the file differs from the one the vectors were computed from")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def prepare_knowledge_base(settings: Settings, progress: Callable[[str], None] | None = None,
                           source: Path = VECTORS_DIR) -> dict:
    """Make sure settings.paths.index_dir holds an index; build it from the official PDFs if not."""
    from medibot.ingestion.loader import load_manifest

    say = progress or (lambda msg: log.info(msg))
    index_dir = settings.paths.index_dir
    if (index_dir / "index.faiss").exists() and (index_dir / "chunks.jsonl").exists():
        return {"status": "ready"}

    data = json.loads((source / "passages.json").read_text(encoding="utf-8"))
    docs = load_manifest(settings.paths.manifest)
    failed: dict[str, str] = {}
    for i, doc in enumerate(docs, 1):
        pdf = settings.paths.raw_dir / doc.file
        expected = data["files"].get(doc.id)
        if pdf.exists() and (expected is None or file_hash(pdf) == expected):
            continue
        say(f"Downloading the official documents ({i}/{len(docs)})")
        if not doc.url:
            failed[doc.id] = "no official address in the manifest"
            continue
        try:
            _download(doc.url, pdf, expected)
        except Exception as exc:  # one unavailable site must not stop the others
            failed[doc.id] = str(exc)
            log.warning("could not get %s: %s", doc.id, exc)

    say("Reading the documents")
    chunks, _ = build_chunks(settings)
    by_id = {c.id: c for c in chunks}
    index = faiss.read_index(str(source / "index.faiss"))
    vectors = index.reconstruct_n(0, index.ntotal)
    keep_rows, keep_chunks, mismatched = [], [], 0
    for row, (cid, digest) in enumerate(data["passages"]):
        chunk = by_id.get(cid)
        if chunk is None:
            continue
        if text_hash(chunk) != digest:
            mismatched += 1
            continue
        keep_rows.append(row)
        keep_chunks.append(chunk)
    if not keep_chunks:
        raise RuntimeError(f"no passage could be rebuilt (download failures: {failed})")

    rebuilt = faiss.IndexFlatIP(vectors.shape[1])
    rebuilt.add(np.ascontiguousarray(vectors[keep_rows], dtype="float32"))
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(rebuilt, str(index_dir / "index.faiss"))
    write_chunks(keep_chunks, index_dir / "chunks.jsonl")
    meta = {"embedding_model": data["embedding_model"], "dimension": int(vectors.shape[1]),
            "count": len(keep_chunks), "built_at": "rebuilt from deploy/vectors",
            "missing_documents": failed, "mismatched_passages": mismatched}
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("knowledge base: %d of %d passages (%d mismatched), failures: %s",
             len(keep_chunks), data["count"], mismatched, failed)
    return {"status": "built", **meta}
