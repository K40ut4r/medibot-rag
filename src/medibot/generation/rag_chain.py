"""Online pipeline.

    question
      -> detect language
      -> emergency check            (stop: emergency guidance, no LLM)
      -> input guard                (stop: prompt injection / dosage request refused)
      -> rewrite follow-up question using conversation memory
      -> dense retrieval -> cross-encoder rerank -> evidence threshold
                                    (stop: "no reliable information" if nothing passes)
      -> LLM answer from the selected passages only
      -> validate citations / detect abstention
      -> verify each statement against its cited source (drop unsupported ones, abstain if none left)
      -> answer + cited sources, each with the excerpt that supports the answer

`stream()` yields events so the UI can show tokens as they arrive:
    {"type": "status", "stage": "retrieving" | "generating" | "verifying"}
    {"type": "token", "text": "..."}     (the DRAFT: verification may still remove sentences)
    {"type": "done", "answer": Answer.to_dict()}
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator

from medibot.config import Settings
from medibot.generation.llm import LLM, LLMError
from medibot.generation.prompts import (
    NO_ANSWER_TOKEN,
    NO_EVIDENCE,
    build_messages,
    build_rewrite_messages,
    build_translate_messages,
)
from medibot.generation.verifier import cited_numbers, split_statements, verify
from medibot.language import SUPPORTED, detect_language
from medibot.retrieval.retriever import Retriever
from medibot.safety.emergency_detector import check_emergency
from medibot.safety.response_guard import check_input, refusal_message, validate_answer
from medibot.schemas import Answer, Citation, Passage

ERROR_MESSAGE = {
    "en": "MediBot's language model is not available right now. Please check that Ollama is running and try again.",
    "fr": "Le modèle de langage de MediBot n'est pas disponible. Vérifiez qu'Ollama est lancé puis réessayez.",
    "ar": "النموذج اللغوي لـ MediBot غير متاح حاليا. تأكد من تشغيل Ollama ثم حاول مرة أخرى.",
}


_EXCERPT_SPLIT = re.compile(r"(?<=[.!?؟;:])\s+|\s*[•▪●]\s*|\s+-{1,2}\s+|\n+")
_CITE = re.compile(r"\s*\[\d+\]")


def best_excerpt(reranker, claims: str, text: str, limit: int = 320) -> str:
    """The sentence of a passage that best supports the answer's claims (scored by the reranker)."""
    pieces = [p.strip() for p in _EXCERPT_SPLIT.split(text) if len(p.strip()) > 15]
    if reranker is None or not claims or len(pieces) < 2:
        excerpt = text
    else:
        scores = reranker.score(claims, pieces)
        i = max(range(len(pieces)), key=scores.__getitem__)
        excerpt = pieces[i]
        if len(excerpt) < 140 and i + 1 < len(pieces):
            excerpt = f"{excerpt} {pieces[i + 1]}"
    return excerpt if len(excerpt) <= limit else excerpt[: limit - 1].rsplit(" ", 1)[0] + "…"


class RAGChain:
    def __init__(self, retriever: Retriever, llm: LLM, settings: Settings):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    # -- helpers -----------------------------------------------------------
    def rewrite(self, question: str, history: list[tuple[str, str]]) -> str:
        """Turn a follow-up ("and for children?") into a standalone question. No history: unchanged."""
        if not history:
            return question
        try:
            rewritten = self.llm.complete(build_rewrite_messages(question, history), num_predict=80, temperature=0)
        except LLMError:
            return question
        rewritten = rewritten.strip().strip('"').splitlines()[0].strip() if rewritten.strip() else ""
        # Guard against a rewriter that answers instead of rewriting.
        return rewritten if 3 < len(rewritten) < 300 else question

    def translate(self, query: str, lang: str) -> list[str]:
        """An English search query for a French or Arabic question; [] when not needed or on failure."""
        if lang == "en" or not self.settings.retrieval.translate_queries:
            return []
        try:
            english = self.llm.complete(build_translate_messages(query), num_predict=80, temperature=0)
        except LLMError:
            return []
        english = english.strip().strip('"').splitlines()[0].strip() if english.strip() else ""
        return [english] if 3 < len(english) < 300 and english != query else []

    @staticmethod
    def _language(question: str, preferred: str | None, history: list[tuple[str, str]]) -> str:
        fallback = preferred if preferred in SUPPORTED else "en"
        if history:
            fallback = detect_language(history[-1][0], fallback)
        return detect_language(question, fallback)

    # -- main entry points -------------------------------------------------
    def stream(
        self, question: str, history: list[tuple[str, str]] | None = None, language: str | None = None
    ) -> Iterator[dict]:
        history = history or []
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        lang = self._language(question, language, history)

        def done(answer: Answer) -> dict:
            timings["total"] = (time.perf_counter() - t_start) * 1000
            answer.timings_ms = {k: round(v, 1) for k, v in timings.items()}
            return {"type": "done", "answer": answer.to_dict()}

        emergency = check_emergency(question, lang)
        if emergency.is_emergency:
            yield done(Answer(emergency.message, lang, "emergency"))
            return
        refusal = check_input(question)
        if refusal:
            yield done(Answer(refusal_message(refusal, lang), lang, "refused", warnings=[refusal]))
            return

        yield {"type": "status", "stage": "retrieving"}
        t = time.perf_counter()
        query = self.rewrite(question, history)
        timings["rewrite"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        alternatives = self.translate(query, lang)
        timings["translation"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        evidence, _ = self.retriever.retrieve(query, alternatives)
        timings["retrieval"] = (time.perf_counter() - t) * 1000
        notices = [emergency.message] if emergency.message else []  # e.g. support numbers on sensitive topics

        if not evidence:
            yield done(Answer(NO_EVIDENCE[lang], lang, "no_evidence", search_query=query, notices=notices))
            return

        yield {"type": "status", "stage": "generating"}
        t = time.perf_counter()
        pieces: list[str] = []
        held = ""  # hold back the first characters until we know it isn't the abstention token
        try:
            for token in self.llm.stream(build_messages(query if history else question, lang, evidence)):
                pieces.append(token)
                if held is not None:
                    held += token
                    start = held.lstrip()
                    if len(start) < len(NO_ANSWER_TOKEN) and NO_ANSWER_TOKEN.startswith(start):
                        continue  # could still become "NO_ANSWER": wait
                    if start.startswith(NO_ANSWER_TOKEN):
                        break  # the model abstained: never show the token
                    token, held = held, None
                yield {"type": "token", "text": token}
        except LLMError as exc:
            yield done(Answer(ERROR_MESSAGE[lang], lang, "error", search_query=query, warnings=[str(exc)]))
            return
        timings["generation"] = (time.perf_counter() - t) * 1000

        guarded = validate_answer("".join(pieces), len(evidence), NO_ANSWER_TOKEN)
        warnings = list(guarded.warnings)
        if guarded.abstained:
            yield done(Answer(NO_EVIDENCE[lang], lang, "no_evidence", search_query=query, warnings=warnings,
                              notices=notices))
            return
        text = guarded.text
        if self.settings.answer.verify:
            yield {"type": "status", "stage": "verifying"}
            t = time.perf_counter()
            check = verify(self.llm, query if history else question, text, evidence)
            timings["verification"] = (time.perf_counter() - t) * 1000
            warnings += check.warnings
            if check.abstain:
                reason = "no statement supported" if not any(check.supported) else "does not answer the question"
                yield done(Answer(NO_EVIDENCE[lang], lang, "no_evidence", search_query=query,
                                  warnings=warnings + [f"verifier: {reason}"], notices=notices))
                return
            text = check.text
        yield done(Answer(text, lang, "answered", self._citations(text, evidence), query, warnings=warnings,
                          notices=notices))

    def _citations(self, text: str, evidence: list[Passage]) -> list[Citation]:
        statements = split_statements(text)
        numbers = cited_numbers(text) or list(range(1, len(evidence) + 1))  # uncited: show what it was given
        citations = []
        for n in numbers:
            claims = " ".join(_CITE.sub("", s) for s in statements if f"[{n}]" in s) or _CITE.sub("", text)
            passage = evidence[n - 1]
            citations.append(Citation.from_passage(n, passage, best_excerpt(self.retriever.reranker, claims,
                                                                           passage.chunk.text)))
        return citations

    def answer(self, question: str, history: list[tuple[str, str]] | None = None, language: str | None = None) -> Answer:
        result = None
        for event in self.stream(question, history, language):
            if event["type"] == "done":
                result = event["answer"]
        assert result is not None
        return Answer(**{**result, "citations": [Citation(**c) for c in result["citations"]]})

    def retrieve_only(self, question: str) -> list[Passage]:
        """The evidence ``answer`` would use for a first question (translation included)."""
        lang = self._language(question, None, [])
        return self.retriever.retrieve(question, self.translate(question, lang))[0]
