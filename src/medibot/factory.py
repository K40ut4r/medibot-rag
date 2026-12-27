"""Build the full pipeline from settings (loads the models once)."""

from __future__ import annotations

import logging

from medibot.config import Settings, get_settings
from medibot.generation.llm import HostedLLM, OllamaLLM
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
    if settings.embeddings.backend == "onnx":
        from medibot.retrieval.onnx_models import OnnxEmbedder

        embedder = OnnxEmbedder(settings.embeddings)
    else:
        embedder = SentenceTransformerEmbedder(settings.embeddings)
    reranker = None
    if settings.reranker.enabled and settings.reranker.backend == "onnx":
        from medibot.retrieval.onnx_models import OnnxReranker

        reranker = OnnxReranker(settings.reranker)
    elif settings.reranker.enabled:
        reranker = CrossEncoderReranker(settings.reranker)
    return Retriever(store, embedder, settings.retrieval, reranker)


def build_chain(settings: Settings | None = None) -> RAGChain:
    settings = settings or get_settings()
    return RAGChain(build_retriever(settings), build_llm(settings), settings)


def build_llm(settings: Settings | None = None):
    settings = settings or get_settings()
    return OllamaLLM(settings.llm) if settings.llm.provider == "ollama" else HostedLLM(settings.llm)
