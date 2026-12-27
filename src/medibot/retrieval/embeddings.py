"""Sentence embeddings for queries and passages.

E5-family models are trained with "query: " and "passage: " prefixes; using the
same prefixes at inference matters for their retrieval quality, so they come from
the configuration rather than being hard-coded.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from medibot.config import EmbeddingConfig


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class Embedder(Protocol):
    model_name: str

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, cfg: EmbeddingConfig):
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg
        self.model_name = cfg.model
        device = resolve_device(cfg.device)
        try:  # use the cached copy without contacting the Hub (slow or offline networks)
            self.model = SentenceTransformer(cfg.model, device=device, local_files_only=True)
        except OSError:
            self.model = SentenceTransformer(cfg.model, device=device)
        if device == "cuda":
            self.model.half()  # fp16: half the VRAM, same retrieval quality

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        vectors = self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.cfg.batch_size,
            normalize_embeddings=True,  # cosine similarity == inner product
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 200,
        )
        return vectors.astype("float32")

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.cfg.query_prefix)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.cfg.passage_prefix)
