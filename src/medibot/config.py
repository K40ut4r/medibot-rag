"""Typed configuration loaded from configs/settings.yaml, overridable by environment variables.

Override any value with MEDIBOT__<SECTION>__<KEY>, for example:
    MEDIBOT__LLM__MODEL=llama3.2:3b
    MEDIBOT__RERANKER__ENABLED=false
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "settings.yaml"
ENV_PREFIX = "MEDIBOT__"


class Paths(BaseModel):
    manifest: Path
    raw_dir: Path
    processed_dir: Path
    index_dir: Path
    database: Path
    evaluation_dir: Path
    reports_dir: Path

    def resolved(self, root: Path) -> Paths:
        return Paths(**{k: (v if v.is_absolute() else root / v) for k, v in self.__dict__.items()})


class IngestionConfig(BaseModel):
    chunk_size: int = 900
    chunk_overlap: int = 150
    min_chunk_chars: int = 80
    header_footer_ratio: float = 0.5


class EmbeddingConfig(BaseModel):
    model: str
    query_prefix: str = ""
    passage_prefix: str = ""
    device: str = "auto"
    batch_size: int = 32
    # sentence-transformers (PyTorch, GPU if any) | onnx (8-bit ONNX export, CPU only: the public deployment)
    backend: str = "sentence-transformers"
    onnx_repo: str = "Xenova/bge-m3"
    onnx_file: str = "onnx/model_int8.onnx"


class RerankerConfig(BaseModel):
    enabled: bool = True
    model: str
    device: str = "auto"
    max_length: int = 512
    backend: str = "sentence-transformers"  # or onnx, as for the embeddings
    onnx_repo: str = "onnx-community/bge-reranker-v2-m3-ONNX"
    onnx_file: str = "onnx/model_int8.onnx"


class RetrievalConfig(BaseModel):
    candidates: int = 20
    top_n: int = 4
    min_score: float = 0.2
    max_per_document: int = 3
    lexical_candidates: int = 10
    translate_queries: bool = False  # also search with an English translation of FR / AR questions  # BM25 results added to the dense candidates (0 = dense only)
    # keep only passages scoring at least this fraction of the best passage's score
    relative_min: float = 0.0
    # ranking weight for documents written for health professionals (1.0 = no preference)
    professional_weight: float = 1.0
    meta_section_weight: float = 1.0  # same idea, for scope / method / acknowledgement sections


class LLMConfig(BaseModel):
    # ollama (local) | gemini | groq | openai (any OpenAI-compatible API at base_url): hosted, for the public demo
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str
    fallback_models: list[str] = []  # hosted: tried in order when the model above hits its rate limit
    api_key_env: str = "GEMINI_API_KEY"  # hosted: name of the environment variable holding the key
    reasoning_effort: str | None = None  # hosted reasoning models: thinking for the answer (it counts against limits)
    short_reasoning_effort: str | None = None  # for the short calls with their own token cap (rewrite, translate, verify)
    temperature: float = 0.1
    num_ctx: int = 4096
    max_tokens: int = 600
    timeout_s: float = 180


class MemoryConfig(BaseModel):
    history_turns: int = 3


class AnswerConfig(BaseModel):
    verify: bool = True  # check every statement against its cited source (generation/verifier.py)


class Settings(BaseModel):
    paths: Paths
    ingestion: IngestionConfig
    embeddings: EmbeddingConfig
    reranker: RerankerConfig
    retrieval: RetrievalConfig
    llm: LLMConfig
    memory: MemoryConfig
    answer: AnswerConfig = AnswerConfig()


def _coerce(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def _apply_env(data: dict[str, Any], environ: dict[str, str]) -> dict[str, Any]:
    for name, raw in environ.items():
        if not name.startswith(ENV_PREFIX):
            continue
        parts = name[len(ENV_PREFIX):].lower().split("__")
        if len(parts) != 2:
            continue
        section, key = parts
        data.setdefault(section, {})[key] = _coerce(raw)
    return data


def load_settings(path: Path | None = None, environ: dict[str, str] | None = None) -> Settings:
    path = path or Path(os.environ.get("MEDIBOT_CONFIG", DEFAULT_CONFIG))
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    data = _apply_env(data, dict(os.environ if environ is None else environ))
    settings = Settings(**data)
    settings.paths = settings.paths.resolved(PROJECT_ROOT)
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
