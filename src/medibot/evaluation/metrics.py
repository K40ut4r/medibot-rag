"""Evaluation metrics. Retrieval is scored at document level against `relevant_docs`."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def hit_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    return float(any(d in relevant for d in retrieved[:k]))


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    return sum(d in relevant for d in top) / len(top) if top else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def key_fact_recall(answer: str, key_facts: list[list[str]]) -> float:
    """Share of key-fact groups for which the answer contains at least one alternative."""
    if not key_facts:
        return 1.0
    text = answer.lower()
    return sum(any(alt.lower() in text for alt in group) for group in key_facts) / len(key_facts)


CITATION = re.compile(r"\[(\d+)\]")


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in CITATION.findall(answer)})


def citation_precision(cited_docs: Sequence[str], relevant: set[str]) -> float | None:
    """Share of cited passages that come from a relevant document (None if nothing is cited)."""
    return sum(d in relevant for d in cited_docs) / len(cited_docs) if cited_docs else None


def mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


@dataclass
class EvalQuestion:
    id: str
    topic: str
    language: str
    question: str
    relevant_docs: set[str]
    key_facts: list[list[str]]
    expect: str = "answer"


def load_questions(path: Path) -> list[EvalQuestion]:
    data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    items = []
    for topic in data.get("topics", []):
        for lang, question in topic["questions"].items():
            items.append(
                EvalQuestion(
                    id=f"{topic['id']}-{lang}",
                    topic=topic["id"],
                    language=lang,
                    question=question,
                    relevant_docs=set(topic["relevant_docs"]),
                    key_facts=topic.get("key_facts", []),
                    expect=topic.get("expect", "answer"),
                )
            )
    for item in data.get("out_of_scope", []):
        items.append(
            EvalQuestion(item["id"], "out_of_scope", item["language"], item["question"], set(), [], "no_evidence")
        )
    return items
