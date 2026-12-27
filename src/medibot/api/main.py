"""FastAPI backend.

    uvicorn medibot.api.main:app --port 8000

Endpoints
    GET    /health                       index, models and Ollama status
    GET    /sources                      documents in the knowledge base
    POST   /chat                         full answer as JSON
    POST   /chat/stream                  NDJSON stream of events (see RAGChain.stream)
    GET    /conversations                saved conversations
    POST   /conversations                create one
    GET    /conversations/{id}           its messages
    PATCH  /conversations/{id}           rename
    DELETE /conversations/{id}           delete one
    DELETE /conversations                delete all
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from medibot import __version__
from medibot.config import get_settings
from medibot.memory.store import ConversationStore

log = logging.getLogger("medibot.api")
STATE: dict = {}


def get_chain():
    if "chain" not in STATE:
        from medibot.factory import build_chain

        STATE["chain"] = build_chain(get_settings())
    return STATE["chain"]


def get_store() -> ConversationStore:
    if "store" not in STATE:
        STATE["store"] = ConversationStore(get_settings().paths.database)
    return STATE["store"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    logging.basicConfig(level=logging.INFO)
    try:
        get_chain()  # load models at start-up, not on the first question
    except Exception as exc:  # keep the API up so /health can explain what is missing
        log.error("pipeline not loaded: %s", exc)
        STATE["load_error"] = str(exc)
    yield


app = FastAPI(title="MediBot API", version=__version__, lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None
    language: str | None = Field(default=None, description="UI language, used when the message is too short to detect")


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    chain = STATE.get("chain")
    ollama_ok = False
    if chain is not None:
        ollama_ok = chain.llm.is_ready()
    return {
        "status": "ok" if chain is not None and ollama_ok else "degraded",
        "version": __version__,
        "pipeline_loaded": chain is not None,
        "load_error": STATE.get("load_error"),
        "passages": len(chain.retriever.store.chunks) if chain else 0,
        "embedding_model": settings.embeddings.model,
        "reranker": settings.reranker.model if settings.reranker.enabled else None,
        "llm": settings.llm.model,
        "llm_ready": ollama_ok,
    }


@app.get("/sources")
def sources() -> list[dict]:
    settings = get_settings()
    data = yaml.safe_load(settings.paths.manifest.read_text(encoding="utf-8"))
    chain = STATE.get("chain")
    counts = chain.retriever.store.documents() if chain else {}
    keys = ["id", "title", "publisher", "year", "language", "topics", "audience", "url", "licence"]
    return [{**{k: d.get(k) for k in keys}, "passages": counts.get(d["id"], 0)} for d in data["documents"]]


def _prepare(req: ChatRequest) -> tuple[str, list[tuple[str, str]]]:
    store = get_store()
    cid = req.conversation_id
    if cid is None or not store.exists(cid):
        cid = store.create(language=req.language)
    history = store.history_pairs(cid, get_settings().memory.history_turns)
    store.add_message(cid, "user", req.message)
    return cid, history


def _save_answer(cid: str, answer: dict) -> None:
    meta = {k: answer[k] for k in ("status", "language", "citations", "search_query", "timings_ms", "warnings", "notices")}
    get_store().add_message(cid, "assistant", answer["answer"], meta)


def _chain_or_503():
    if "chain" not in STATE:
        raise HTTPException(503, f"pipeline not loaded: {STATE.get('load_error', 'starting')}")
    return STATE["chain"]


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    chain = _chain_or_503()
    cid, history = _prepare(req)
    answer = chain.answer(req.message, history, req.language).to_dict()
    _save_answer(cid, answer)
    return {"conversation_id": cid, **answer}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    chain = _chain_or_503()
    cid, history = _prepare(req)

    def events() -> Iterator[str]:
        yield json.dumps({"type": "conversation", "conversation_id": cid}) + "\n"
        for event in chain.stream(req.message, history, req.language):
            if event["type"] == "done":
                _save_answer(cid, event["answer"])
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/conversations")
def list_conversations(limit: int = 50) -> list[dict]:
    return get_store().list(limit)


@app.post("/conversations")
def create_conversation() -> dict:
    return {"id": get_store().create()}


@app.get("/conversations/{cid}")
def get_conversation(cid: str) -> dict:
    store = get_store()
    if not store.exists(cid):
        raise HTTPException(404, "conversation not found")
    return {"id": cid, "messages": store.messages(cid)}


@app.patch("/conversations/{cid}")
def rename_conversation(cid: str, req: RenameRequest) -> dict:
    get_store().rename(cid, req.title)
    return {"id": cid, "title": req.title}


@app.delete("/conversations/{cid}")
def delete_conversation(cid: str) -> dict:
    get_store().delete(cid)
    return {"deleted": cid}


@app.delete("/conversations")
def delete_all_conversations() -> dict:
    get_store().clear()
    return {"deleted": "all"}
