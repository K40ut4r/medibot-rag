"""FAISS index of passage embeddings, stored with its passages and build metadata.

The index is saved as three plain files, with no pickle (v1 used
``allow_dangerous_deserialization=True``, which executes code from the index file):
    index.faiss   the vectors
    chunks.jsonl  the passage for each vector, in the same order
    meta.json     embedding model, dimension, count, build time
Loading refuses an index built with a different embedding model than the one
configured, since its vectors would be meaningless for new queries.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import faiss
import numpy as np

from medibot.ingestion.pipeline import read_chunks, write_chunks
from medibot.retrieval.embeddings import Embedder
from medibot.schemas import Chunk


class VectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk], meta: dict):
        if index.ntotal != len(chunks):
            raise ValueError(f"index has {index.ntotal} vectors but {len(chunks)} chunks")
        self.index = index
        self.chunks = chunks
        self.meta = meta

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> VectorStore:
        vectors = embedder.embed_passages([c.search_text for c in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])  # exact search; fine for thousands of passages
        index.add(vectors)
        meta = {
            "embedding_model": embedder.model_name,
            "dimension": int(vectors.shape[1]),
            "count": len(chunks),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        return cls(index, chunks, meta)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        write_chunks(self.chunks, directory / "chunks.jsonl")
        (directory / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, expected_model: str | None = None) -> VectorStore:
        if not (directory / "index.faiss").exists():
            raise FileNotFoundError(f"no index in {directory}; run `python scripts/build_index.py` first")
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if expected_model and meta["embedding_model"] != expected_model:
            raise ValueError(
                f"index was built with {meta['embedding_model']!r} but settings use {expected_model!r}; "
                "rebuild it with `python scripts/build_index.py`"
            )
        index = faiss.read_index(str(directory / "index.faiss"))
        return cls(index, read_chunks(directory / "chunks.jsonl"), meta)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        scores, ids = self.index.search(query_vector.reshape(1, -1).astype("float32"), min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1]

    def documents(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
        return counts
