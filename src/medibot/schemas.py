"""Data structures shared across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SourceDocument:
    """One entry of data/sources.yaml."""

    id: str
    file: str
    title: str
    publisher: str
    language: str
    topics: list[str]
    audience: str
    year: int | None = None
    url: str | None = None
    licence: str = ""
    text_fixes: list[str] = field(default_factory=list)
    # Manual corrections of extraction errors, checked against the page image:
    # [{page: 7, find: "...", replace: "...", section: "..."}]. One that no longer matches fails the build.
    corrections: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceDocument:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Page:
    doc_id: str
    page: int  # 1-based, as printed by PDF viewers
    text: str
    headings: list[str] = field(default_factory=list)  # lines of `text` printed as section headings


@dataclass
class Chunk:
    """A passage of one page of one document: the unit we embed, retrieve and cite."""

    id: str
    doc_id: str
    title: str
    publisher: str
    language: str
    page: int
    text: str
    topics: list[str] = field(default_factory=list)
    url: str | None = None
    year: int | None = None
    audience: str = "public"  # public | professional
    section: str = ""  # heading of the section the passage belongs to

    @property
    def search_text(self) -> str:
        """What is embedded and reranked: the passage with its section heading."""
        if not self.section or self.text.startswith(self.section):
            return self.text
        return f"{self.section}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Passage:
    """A retrieved chunk with its scores."""

    chunk: Chunk
    dense_score: float
    rerank_score: float | None = None

    @property
    def score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.dense_score

    def to_dict(self) -> dict[str, Any]:
        return {"chunk": self.chunk.to_dict(), "dense_score": self.dense_score, "rerank_score": self.rerank_score}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Passage:
        return cls(Chunk.from_dict(data["chunk"]), data["dense_score"], data.get("rerank_score"))


@dataclass
class Citation:
    number: int  # the [n] used in the answer
    doc_id: str
    title: str
    publisher: str
    page: int
    url: str | None
    excerpt: str
    score: float
    year: int | None = None
    language: str = ""
    audience: str = "public"
    section: str = ""

    @classmethod
    def from_passage(cls, number: int, passage: Passage, excerpt: str | None = None) -> Citation:
        c = passage.chunk
        return cls(number, c.doc_id, c.title, c.publisher, c.page, c.url, excerpt or c.text[:300],
                   round(passage.score, 4), c.year, c.language, c.audience, c.section)


@dataclass
class Answer:
    answer: str
    language: str
    status: str  # answered | no_evidence | emergency | refused | error
    citations: list[Citation] = field(default_factory=list)
    search_query: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)  # internal diagnostics (logged, not shown to users)
    notices: list[str] = field(default_factory=list)  # shown to users, e.g. support numbers on sensitive topics

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
