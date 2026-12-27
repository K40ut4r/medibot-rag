"""Cross-encoder reranking.

The bi-encoder (embeddings) compares a query and a passage that were encoded
separately; it is fast but coarse. A cross-encoder reads the question and the
passage together and scores their relevance much more precisely, so we use it on
the ~20 dense candidates only. Its score (0-1) is also what decides whether the
evidence is strong enough to answer at all.
"""

from __future__ import annotations

from typing import Protocol

from medibot.config import RerankerConfig
from medibot.retrieval.embeddings import resolve_device


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, cfg: RerankerConfig):
        from sentence_transformers import CrossEncoder

        self.model_name = cfg.model
        device = resolve_device(cfg.device)
        try:  # use the cached copy without contacting the Hub (slow or offline networks)
            self.model = CrossEncoder(cfg.model, device=device, max_length=cfg.max_length, local_files_only=True)
        except OSError:
            self.model = CrossEncoder(cfg.model, device=device, max_length=cfg.max_length)
        if device == "cuda":
            self.model.model.half()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        import math

        scores = [float(s) for s in self.model.predict([(query, p) for p in passages], show_progress_bar=False)]
        # Some versions/models return logits: map them to a 0-1 relevance score.
        if any(s < 0 or s > 1 for s in scores):
            scores = [1 / (1 + math.exp(-s)) for s in scores]
        return scores
