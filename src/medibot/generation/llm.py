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


PROVIDER_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "groq": "https://api.groq.com/openai/v1",
}
RATE_LIMITED = {429, 498, 503}  # rate limit, capacity exceeded, overloaded: try the next model


class HostedLLM:
    """A hosted model behind an OpenAI-compatible chat API (Gemini, Groq...), streamed over SSE.

    Free plans limit requests and tokens per minute and per day, per model, so when a
    model is rate-limited, or overloaded and silent past `timeout_s`, the next one in
    `fallback_models` answers instead.
    Options use the Ollama names (`num_predict`, `temperature`) so the chain does
    not depend on the provider.
    """

    def __init__(self, cfg: LLMConfig, api_key: str | None = None):
        import os

        self.cfg = cfg
        self.model = cfg.model
        self.models = [cfg.model, *[m for m in cfg.fallback_models if m != cfg.model]]
        key = api_key or os.environ.get(cfg.api_key_env, "")
        base = cfg.base_url if cfg.base_url.startswith("https://") else PROVIDER_URLS[cfg.provider]
        self.client = httpx.Client(base_url=base, timeout=httpx.Timeout(cfg.timeout_s, connect=10),
                                   headers={"Authorization": f"Bearer {key}"})
        self.has_key = bool(key)
        self.last_model = self.model

    def _payload(self, model: str, messages: list[dict[str, str]], **options) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": options.get("temperature", self.cfg.temperature),
            "max_tokens": options.get("num_predict", self.cfg.max_tokens),
        }
        effort = self.cfg.reasoning_effort
        if "num_predict" in options and self.cfg.short_reasoning_effort:
            effort = self.cfg.short_reasoning_effort  # a short task with a small cap: thinking would use it up
        effort = effort or ("low" if model.startswith("openai/gpt-oss") else None)
        if effort:
            payload["reasoning_effort"] = effort  # thinking tokens count against the limits; the tasks are short
        return payload

    def stream(self, messages: list[dict[str, str]], **options) -> Iterator[str]:
        if not self.has_key:
            raise LLMError(f"no API key: set {self.cfg.api_key_env}")
        last_error = ""
        for model in self.models:
            sent = False
            try:
                with self.client.stream("POST", "/chat/completions", json=self._payload(model, messages, **options)) as r:
                    if r.status_code in RATE_LIMITED:
                        r.read()
                        last_error = f"{model}: {r.status_code} {r.text[:160]}"
                        continue
                    if r.status_code != 200:
                        r.read()
                        raise LLMError(f"{self.cfg.provider} returned {r.status_code} for {model}: {r.text[:200]}")
                    self.last_model = model
                    in_think = False
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        choice = (json.loads(data).get("choices") or [{}])[0]
                        token = (choice.get("delta") or {}).get("content") or ""
                        if "<think>" in token:
                            in_think = True
                        if in_think:
                            if "</think>" not in token:
                                continue
                            in_think, token = False, token.split("</think>", 1)[1]
                        if token:
                            sent = True
                            yield token
                    return
            except httpx.TimeoutException as exc:
                if sent:  # part of the answer is already shown: another model would repeat it
                    raise LLMError(f"{model} stopped answering: {exc}") from exc
                last_error = f"{model}: no reply in {self.cfg.timeout_s} s (overloaded)"
                continue
            except httpx.HTTPError as exc:
                raise LLMError(f"cannot reach {self.cfg.provider}: {exc}") from exc
        raise LLMError(f"every model is rate-limited or overloaded right now ({last_error})")

    def complete(self, messages: list[dict[str, str]], **options) -> str:
        return THINK_BLOCK.sub("", "".join(self.stream(messages, **options))).strip()

    def is_ready(self) -> bool:
        return self.has_key


GroqLLM = HostedLLM  # earlier name
