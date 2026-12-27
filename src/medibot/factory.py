"""Build the full pipeline from settings (loads the models once)."""

from __future__ import annotations

import logging

from medibot.config import Settings, get_settings
from medibot.generation.llm import OllamaLLM
from medibot.generation.rag_chain import RAGChain
from medibot.retrieval.embeddings import SentenceTransformerEmbedder
from medibot.retrieval.reranker import CrossEncoderReranker
from medibot.retrieval.retriever import Retriever
from medibot.retrieval.vector_store import VectorStore

log = logging.getLogger(__name__)


def build_retriever(settings: Settings | None = None) -> Retriever:
    settings = settings or get_settings()
    store = VectorStore.load(settings.paths.index_dir, settings.embeddings.model)
    log.info("index: %d passages from %d documents", len(store.chunks), len(store.documents()))
    embedder = SentenceTransformerEmbedder(settings.embeddings)
    reranker = CrossEncoderReranker(settings.reranker) if settings.reranker.enabled else None
    return Retriever(store, embedder, settings.retrieval, reranker)


def build_chain(settings: Settings | None = None) -> RAGChain:
    settings = settings or get_settings()
    return RAGChain(build_retriever(settings), OllamaLLM(settings.llm), settings)
