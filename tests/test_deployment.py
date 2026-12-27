"""Public deployment: Groq client, in-process backend, knowledge-base rebuild from vectors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import faiss
import httpx
import numpy as np
import pytest

from medibot.config import LLMConfig
from medibot.generation.llm import HostedLLM, LLMError
from medibot.memory.store import ConversationStore
from medibot.schemas import Chunk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
from backend import BackendError, EmbeddedBackend  # noqa: E402


def sse(*tokens: str) -> str:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': t}}]})}" for t in tokens]
    return "\n\n".join([*lines, "data: [DONE]"]) + "\n\n"


def groq(handler, fallback=("small-model",)) -> HostedLLM:
    llm = HostedLLM(LLMConfig(provider="groq", model="big-model", fallback_models=list(fallback)), api_key="test")
    llm.client = httpx.Client(base_url="https://api.groq.test", transport=httpx.MockTransport(handler))
    return llm


def test_groq_streams_tokens_and_maps_ollama_options():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, text=sse("Hel", "lo"))

    assert groq(handler).complete([{"role": "user", "content": "hi"}], num_predict=80, temperature=0) == "Hello"
    assert seen["max_tokens"] == 80 and seen["temperature"] == 0 and seen["stream"] is True


def test_answers_think_but_short_capped_calls_do_not():
    efforts = []

    def handler(request: httpx.Request) -> httpx.Response:
        efforts.append(json.loads(request.content).get("reasoning_effort"))
        return httpx.Response(200, text=sse("ok"))

    cfg = LLMConfig(provider="gemini", model="m", reasoning_effort="low", short_reasoning_effort="minimal")
    llm = HostedLLM(cfg, api_key="test")
    llm.client = httpx.Client(base_url="https://gemini.test", transport=httpx.MockTransport(handler))
    llm.complete([{"role": "user", "content": "answer"}])
    llm.complete([{"role": "user", "content": "translate"}], num_predict=80)
    assert efforts == ["low", "minimal"]


def test_a_silent_model_is_skipped_before_it_says_anything():
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        asked.append(model)
        if model == "big-model":
            raise httpx.ReadTimeout("no reply", request=request)
        return httpx.Response(200, text=sse("ok"))

    llm = groq(handler)
    assert llm.complete([{"role": "user", "content": "hi"}]) == "ok"
    assert asked == ["big-model", "small-model"] and llm.last_model == "small-model"


def test_groq_falls_back_to_the_next_model_when_rate_limited():
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        asked.append(model)
        if model == "big-model":
            return httpx.Response(429, json={"error": {"message": "rate limit"}})
        return httpx.Response(200, text=sse("ok"))

    llm = groq(handler)
    assert llm.complete([{"role": "user", "content": "hi"}]) == "ok"
    assert asked == ["big-model", "small-model"] and llm.last_model == "small-model"


def test_groq_reports_when_every_model_is_rate_limited_and_when_the_key_is_missing():
    llm = groq(lambda r: httpx.Response(429, text="slow down"))
    with pytest.raises(LLMError, match="rate-limited"):
        llm.complete([{"role": "user", "content": "hi"}])
    no_key = HostedLLM(LLMConfig(provider="gemini", model="m", api_key_env="MEDIBOT_TEST_NO_SUCH_KEY"))
    assert not no_key.is_ready()
    with pytest.raises(LLMError, match="no API key"):
        no_key.complete([{"role": "user", "content": "hi"}])


class FakeChain:
    class llm:  # noqa: N801
        @staticmethod
        def is_ready() -> bool:
            return True

    def stream(self, question, history, language):
        yield {"type": "status", "stage": "generating"}
        yield {"type": "done", "answer": {"answer": f"answer to {question}", "status": "answered", "language": "en",
                                         "citations": [], "search_query": question, "timings_ms": {},
                                         "warnings": [], "notices": []}}


class FakeSettings:
    class memory:  # noqa: N801
        history_turns = 3


def visitor(limit: int = 0) -> EmbeddedBackend:
    return EmbeddedBackend(FakeChain(), FakeSettings(), ConversationStore(":memory:"), max_questions=limit)


def test_embedded_visitors_never_see_each_other_and_the_limit_applies():
    alice, bob = visitor(limit=2), visitor()
    events = list(alice.stream("salt?", None, "en"))
    cid = events[0]["conversation_id"]
    assert events[-1]["answer"]["answer"] == "answer to salt?"
    assert [m["role"] for m in alice.conversation(cid)["messages"]] == ["user", "assistant"]
    assert bob.conversations() == [] and bob.conversation(cid) is None
    list(alice.stream("sugar?", cid, "en"))
    with pytest.raises(BackendError, match="limit"):
        list(alice.stream("fat?", cid, "en"))


def test_rebuild_pairs_passages_with_vectors_by_text_and_drops_mismatches(tmp_path, monkeypatch):
    from medibot import deploy

    chunks = [Chunk(id=f"d:p1:c{i}", doc_id="d", title="T", publisher="P", language="en", page=1,
                    text=f"passage number {i}", topics=[], url=None) for i in range(3)]
    vectors = np.eye(3, 4, dtype="float32")
    source = tmp_path / "vectors"
    source.mkdir()
    index = faiss.IndexFlatIP(4)
    index.add(vectors)
    faiss.write_index(index, str(source / "index.faiss"))
    passages = [[c.id, deploy.text_hash(c)] for c in chunks]
    passages[1][1] = "0" * 16  # the text of passage 1 changed since the vectors were computed
    (source / "passages.json").write_text(json.dumps({"embedding_model": "m", "count": 3, "files": {},
                                                      "passages": passages}), encoding="utf-8")

    class S:
        class paths:  # noqa: N801
            index_dir = tmp_path / "index"
            raw_dir = tmp_path / "raw"
            manifest = tmp_path / "sources.yaml"

    monkeypatch.setattr("medibot.ingestion.loader.load_manifest", lambda path: [])
    monkeypatch.setattr(deploy, "build_chunks", lambda settings: (chunks, None))
    result = deploy.prepare_knowledge_base(S, source=source)
    assert result["count"] == 2 and result["mismatched_passages"] == 1
    rebuilt = faiss.read_index(str(S.paths.index_dir / "index.faiss"))
    assert np.array_equal(rebuilt.reconstruct_n(0, 2), vectors[[0, 2]])
    assert deploy.prepare_knowledge_base(S, source=source) == {"status": "ready"}


def test_the_app_finds_medibot_without_it_being_installed():
    """Streamlit Cloud does not install the package: src/ must be on the path before any medibot import."""
    lines = (Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py").read_text(encoding="utf-8").splitlines()
    path_line = next(i for i, line in enumerate(lines) if line.startswith("    sys.path.insert(0, str(ROOT / \"src\"))"))
    imports = [i for i, line in enumerate(lines) if "from medibot" in line or "import medibot" in line]
    assert imports and path_line < min(imports)
