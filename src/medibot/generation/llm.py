"""Minimal Ollama client over its HTTP API (no extra SDK), with streaming.

`think: false` turns off the reasoning trace of thinking models (qwen3, deepseek-r1)
so answers start immediately; models without that mode ignore it. Any leftover
<think>...</think> block is stripped anyway.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Protocol

import httpx

from medibot.config import LLMConfig

THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    model: str

    def stream(self, messages: list[dict[str, str]], **options) -> Iterator[str]: ...

    def complete(self, messages: list[dict[str, str]], **options) -> str: ...


class OllamaLLM:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.model = cfg.model
        self.client = httpx.Client(base_url=cfg.base_url, timeout=httpx.Timeout(cfg.timeout_s, connect=5))

    def _payload(self, messages: list[dict[str, str]], stream: bool, **options) -> dict:
        opts = {"temperature": self.cfg.temperature, "num_ctx": self.cfg.num_ctx, "num_predict": self.cfg.max_tokens}
        opts.update(options)
        return {"model": self.model, "messages": messages, "stream": stream, "think": False, "options": opts}

    def stream(self, messages: list[dict[str, str]], **options) -> Iterator[str]:
        in_think = False
        try:
            with self.client.stream("POST", "/api/chat", json=self._payload(messages, True, **options)) as r:
                if r.status_code != 200:
                    r.read()
                    raise LLMError(f"Ollama returned {r.status_code}: {r.text[:200]}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise LLMError(data["error"])
                    token = data.get("message", {}).get("content", "")
                    # Drop a <think> block if the model emits one despite think=false.
                    if "<think>" in token:
                        in_think = True
                    if in_think:
                        if "</think>" in token:
                            in_think = False
                            token = token.split("</think>", 1)[1]
                        else:
                            continue
                    if token:
                        yield token
                    if data.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise LLMError(f"cannot reach Ollama at {self.cfg.base_url}: {exc}") from exc

    def complete(self, messages: list[dict[str, str]], **options) -> str:
        return THINK_BLOCK.sub("", "".join(self.stream(messages, **options))).strip()

    def available_models(self) -> list[str]:
        try:
            r = self.client.get("/api/tags", timeout=3)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except (httpx.HTTPError, ValueError):
            return []

    def is_ready(self) -> bool:
        return self.model in self.available_models()
