"""Test fixtures: a tiny in-memory pipeline with a deterministic fake embedder and LLM,
so the tests run in CI without downloading models or running Ollama."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator

import numpy as np
import pytest

from medibot.config import load_settings
from medibot.generation.rag_chain import RAGChain
from medibot.retrieval.retriever import Retriever
from medibot.retrieval.vector_store import VectorStore
from medibot.schemas import Chunk

DIM = 64


def _vector(text: str) -> np.ndarray:
    """Bag-of-words hashing: texts sharing words get similar vectors."""
    v = np.zeros(DIM, dtype="float32")
    for word in re.findall(r"\w+", text.lower()):
        if len(word) > 2:
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeEmbedder:
    model_name = "fake-embedder"

    def embed_queries(self, texts):
        return np.stack([_vector(t) for t in texts])

    def embed_passages(self, texts):
        return np.stack([_vector(t) for t in texts])


class FakeReranker:
    """Relevance = share of query words found in the passage."""

    def score(self, query, passages):
        words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 3}
        return [len(words & set(re.findall(r"\w+", p.lower()))) / max(len(words), 1) for p in passages]


class FakeLLM:
    model = "fake-llm"

    def __init__(self, reply: str = "Adults should eat less than 5 g of salt per day [1].",
                 verdict: str | None = None):
        """`verdict`: reply to the verification prompt; default: every statement SUPPORTED."""
        self.reply = reply
        self.verdict = verdict
        self.calls: list[list[dict]] = []
        self.answer_calls: list[list[dict]] = []  # calls that draft an answer (streamed)

    def stream(self, messages, **options) -> Iterator[str]:
        self.calls.append(messages)
        self.answer_calls.append(messages)
        yield from re.findall(r"\S+\s*", self.reply)

    def complete(self, messages, **options) -> str:
        self.calls.append(messages)
        prompt = messages[-1]["content"]
        if "fact-checker" in prompt:
            if self.verdict is not None:
                return self.verdict
            n = len(re.findall(r"^\d+\. ", prompt.split("ANSWER STATEMENTS:")[1], re.MULTILINE))
            return "\n".join(f"{i}: SUPPORTED" for i in range(1, n + 1)) + "\nQUESTION: ANSWERS"
        return "How much salt should children eat per day?"

    def is_ready(self) -> bool:
        return True


CHUNKS = [
    Chunk("who:p1:c0", "who-healthy-diet", "Healthy diet", "WHO", "en", 1,
          "Keeping salt intake to less than 5 g per day helps prevent hypertension in adults.", ["nutrition"]),
    Chunk("who:p2:c0", "who-healthy-diet", "Healthy diet", "WHO", "en", 2,
          "Eat at least 400 g of fruit and vegetables per day.", ["nutrition"]),
    Chunk("pa:p7:c0", "who-physical-activity", "Physical activity", "WHO", "en", 7,
          "Adults should do at least 150 to 300 minutes of moderate physical activity per week.", ["activity"]),
    Chunk("asthma:p4:c0", "has-asthma-followup", "Asthma follow-up", "HAS", "en", 4,
          "Asthma control is assessed on daytime symptoms, night waking and reliever use.", ["asthma"]),
]


@pytest.fixture
def settings():
    return load_settings(environ={})


@pytest.fixture
def store():
    return VectorStore.build(CHUNKS, FakeEmbedder())


@pytest.fixture
def retriever(store, settings):
    return Retriever(store, FakeEmbedder(), settings.retrieval, FakeReranker())


@pytest.fixture
def make_chain(retriever, settings):
    def _make(reply: str | None = None, verdict: str | None = None) -> tuple[RAGChain, FakeLLM]:
        llm = FakeLLM(reply, verdict) if reply is not None else FakeLLM(verdict=verdict)
        return RAGChain(retriever, llm, settings), llm

    return _make
