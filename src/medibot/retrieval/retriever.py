"""Online retrieval: dense + keyword candidates, then reranking, then evidence selection.

A comparison question ("difference between carbohydrates and proteins") is also searched
part by part: no single passage compares the two, so the cross-encoder scores every
passage low against the whole question, while each part has good passages.
"""

from __future__ import annotations

import re

from medibot.config import RetrievalConfig
from medibot.retrieval.embeddings import Embedder
from medibot.retrieval.lexical import BM25, comparison_parts
from medibot.retrieval.reranker import Reranker
from medibot.retrieval.vector_store import VectorStore
from medibot.schemas import Passage

META_SECTION = re.compile(
    r"^\s*(\d+(\.\d+)*\.?\s*)?(scope|introduction|background|methods?|methodology|acknowledge?ments?|foreword|"
    r"preface|contents|table of contents|abbreviations|acronyms|glossary|references|bibliography|annex(es)?|"
    r"adoption and dissemination|implications for surveillance|implementation|guideline development|"
    r"from guidelines to action|contexte|objectifs?|champ|cible|méthode|méthodologie|remerciements|sommaire|"
    r"avant-propos|préface|abréviations|acronymes|références|bibliographie|annexes?|introduction générale)\b",
    re.IGNORECASE,
)


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, cfg: RetrievalConfig, reranker: Reranker | None = None):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.cfg = cfg
        self._bm25: BM25 | None = None

    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([c.search_text for c in self.store.chunks])
        return self._bm25

    def candidates(self, query: str, k: int | None = None) -> list[Passage]:
        """Dense candidates, best first, followed by keyword candidates the dense search missed."""
        vector = self.embedder.embed_queries([query])[0]
        passages = [Passage(chunk, score) for chunk, score in self.store.search(vector, k or self.cfg.candidates)]
        if self.cfg.lexical_candidates > 0:
            seen = {p.chunk.id for p in passages}
            for i, _ in self.bm25.search(query, self.cfg.lexical_candidates):
                chunk = self.store.chunks[i]
                if chunk.id not in seen:
                    seen.add(chunk.id)
                    passages.append(Passage(chunk, 0.0))
        return passages

    def rerank(self, query: str, passages: list[Passage]) -> list[Passage]:
        if self.reranker is None or not passages:
            return passages
        for passage, score in zip(passages, self.reranker.score(query, [p.chunk.search_text for p in passages]), strict=True):
            passage.rerank_score = score
        return sorted(passages, key=lambda p: p.score, reverse=True)

    def priority(self, passage: Passage) -> float:
        """Ranking key: the relevance score, lowered for documents written for professionals and for
        sections about the document itself (scope, method, acknowledgements), which match questions
        like "what does the WHO recommend" without containing the recommendation."""
        weight = self.cfg.professional_weight if passage.chunk.audience == "professional" else 1.0
        if META_SECTION.search(passage.chunk.section):
            weight *= self.cfg.meta_section_weight
        return passage.score * weight

    def select(self, ranked: list[Passage]) -> list[Passage]:
        """Keep the most relevant passages, a few per document at most.

        A passage is kept only if its relevance score passes the absolute threshold AND is not far
        below the best passage (`relative_min`): a passage that merely shares a few words with the
        question scores much lower than one that answers it.
        """
        if not ranked:
            return []
        if self.reranker is None:
            threshold = -1.0
        else:
            threshold = max(self.cfg.min_score, self.cfg.relative_min * max(p.score for p in ranked))
        selected: list[Passage] = []
        per_doc: dict[str, int] = {}
        for passage in sorted(ranked, key=self.priority, reverse=True):
            if passage.score < threshold:
                continue
            doc = passage.chunk.doc_id
            if per_doc.get(doc, 0) >= self.cfg.max_per_document:
                continue
            per_doc[doc] = per_doc.get(doc, 0) + 1
            selected.append(passage)
            if len(selected) == self.cfg.top_n:
                break
        return selected

    def retrieve(self, query: str, alternatives: list[str] | None = None) -> tuple[list[Passage], list[Passage]]:
        """Return (evidence, all ranked candidates). Evidence is empty when nothing is relevant enough.

        ``alternatives`` are other phrasings of the same question (an English translation of a
        French or Arabic one): each is searched and reranked, and a passage keeps its best score.
        The cross-encoder scores "Quels sont les déclencheurs des maux de tête ?" at 0.02 against
        an English passage that answers it, and its English translation at 0.9.
        """
        parts = comparison_parts(query)
        for alt in alternatives or []:
            parts = parts or comparison_parts(alt)
        if not parts:
            best: dict[str, Passage] = {}
            for q in [query, *(alternatives or [])]:
                for p in self.rerank(q, self.candidates(q)):
                    if p.chunk.id not in best or p.score > best[p.chunk.id].score:
                        best[p.chunk.id] = p
            ranked = sorted(best.values(), key=lambda p: p.score, reverse=True)
            return self.select(ranked), ranked
        # Comparison: evidence for each side, alternating, so both are represented.
        per_part = [self.select(self.rerank(part, self.candidates(part))) for part in parts]
        evidence: list[Passage] = []
        for group in zip(*[p + [None] * self.cfg.top_n for p in per_part], strict=False):
            for passage in group:
                if passage is not None and passage.chunk.id not in {e.chunk.id for e in evidence}:
                    evidence.append(passage)
        evidence = evidence[: self.cfg.top_n]
        return evidence, sorted(evidence, key=lambda p: p.score, reverse=True)
