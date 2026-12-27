"""How the interface reaches MediBot.

HttpBackend      the FastAPI service (local setup: `uvicorn medibot.api.main:app`)
EmbeddedBackend  the pipeline inside the Streamlit process (public deployment, MEDIBOT_MODE=embedded).
                 Conversations are kept per browser session, in memory: visitors never
                 see each other's history, and nothing is written to disk.

Both expose the same methods, returning the same JSON shapes as the API.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import yaml

SOURCE_KEYS = ["id", "title", "publisher", "year", "language", "topics", "audience", "url", "licence"]


class BackendError(RuntimeError):
    pass


class HttpBackend:
    embedded = False

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.label = self.url

    def health(self) -> dict | None:
        try:
            return httpx.get(f"{self.url}/health", timeout=3).json()
        except (httpx.HTTPError, ValueError):
            return None

    def sources(self) -> list[dict] | None:
        try:
            return httpx.get(f"{self.url}/sources", timeout=5).json()
        except (httpx.HTTPError, ValueError):
            return None

    def _get(self, path: str):
        try:
            r = httpx.get(f"{self.url}{path}", timeout=10)
            return r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None

    def conversation(self, cid: str) -> dict | None:
        return self._get(f"/conversations/{cid}")

    def conversations(self, limit: int = 100) -> list[dict] | None:
        return self._get(f"/conversations?limit={limit}")

    def delete(self, cid: str | None = None) -> None:
        try:
            httpx.delete(f"{self.url}/conversations" + (f"/{cid}" if cid else ""), timeout=10)
        except httpx.HTTPError:
            pass

    def stream(self, message: str, cid: str | None, language: str) -> Iterator[dict]:
        payload = {"message": message, "conversation_id": cid, "language": language}
        try:
            with httpx.stream("POST", f"{self.url}/chat/stream", json=payload,
                              timeout=httpx.Timeout(240, connect=5)) as r:
                if r.status_code != 200:
                    r.read()
                    raise BackendError(r.json().get("detail", r.text))
                for line in r.iter_lines():
                    if line:
                        yield json.loads(line)
        except httpx.HTTPError as exc:
            raise BackendError(str(exc)) from exc


class EmbeddedBackend:
    embedded = True
    label = "MediBot"

    def __init__(self, chain, settings, store, max_questions: int = 0):
        self.chain = chain
        self.settings = settings
        self.store = store  # this visitor's ConversationStore(":memory:")
        self.max_questions = max_questions
        self.asked = 0

    def health(self) -> dict:
        llm = self.chain.llm
        ready = llm.is_ready()
        return {
            "status": "ok" if ready else "degraded",
            "pipeline_loaded": True,
            "passages": len(self.chain.retriever.store.chunks),
            "embedding_model": f"{self.settings.embeddings.model} (8-bit ONNX)",
            "reranker": f"{self.settings.reranker.model} (8-bit ONNX)" if self.settings.reranker.enabled else None,
            "llm": self.settings.llm.model,
            "provider": self.settings.llm.provider,
            "llm_ready": ready,
            "load_error": None if ready else f"no API key: set {self.settings.llm.api_key_env}",
        }

    def sources(self) -> list[dict]:
        docs = yaml.safe_load(Path(self.settings.paths.manifest).read_text(encoding="utf-8"))["documents"]
        counts = self.chain.retriever.store.documents()
        return [{**{k: d.get(k) for k in SOURCE_KEYS}, "passages": counts.get(d["id"], 0)} for d in docs]

    def conversation(self, cid: str) -> dict | None:
        return {"id": cid, "messages": self.store.messages(cid)} if self.store.exists(cid) else None

    def conversations(self, limit: int = 100) -> list[dict]:
        return self.store.list(limit)

    def delete(self, cid: str | None = None) -> None:
        self.store.delete(cid) if cid else self.store.clear()

    def stream(self, message: str, cid: str | None, language: str) -> Iterator[dict]:
        if self.max_questions and self.asked >= self.max_questions:
            raise BackendError("limit")
        self.asked += 1
        if cid is None or not self.store.exists(cid):
            cid = self.store.create(language=language)
        history = self.store.history_pairs(cid, self.settings.memory.history_turns)
        self.store.add_message(cid, "user", message[:2000])
        yield {"type": "conversation", "conversation_id": cid}
        for event in self.chain.stream(message[:2000], history, language):
            if event["type"] == "done":
                answer = event["answer"]
                meta = {k: answer[k] for k in ("status", "language", "citations", "search_query",
                                               "timings_ms", "warnings", "notices")}
                self.store.add_message(cid, "assistant", answer["answer"], meta)
            yield event
