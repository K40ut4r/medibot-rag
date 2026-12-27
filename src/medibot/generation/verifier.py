"""Answer verification: check every statement of a drafted answer against its cited sources.

A citation does not make a statement correct: a small model can cite a passage about
coeliac disease for "anemia causes fatigue", or turn a figure for pregnant women into a
rule for everyone. After drafting, the model is asked a second, narrow question:

    for each numbered statement, does the cited source state it, about the same condition
    and the same group of people, without making it stronger or more general?
    and do the supported statements answer the question?

Unsupported statements are removed. If none is left, or the statements do not answer the
question, MediBot abstains. If the check itself fails (model down, unreadable reply), the
draft is kept and a warning is recorded, so a verifier problem never hides a correct answer
without trace.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from medibot.evaluation.metrics import CITATION
from medibot.generation.llm import LLM, LLMError
from medibot.generation.prompts import format_sources
from medibot.safety.response_guard import drop_sentences
from medibot.schemas import Passage

VERIFY_PROMPT = """You are a strict medical fact-checker. Check a health assistant's answer against its SOURCES.

QUESTION: {question}

SOURCES:
{sources}

ANSWER STATEMENTS:
{statements}

For each statement decide:
- SUPPORTED: the cited source(s) clearly state it, about the same disease or condition and the same group of people.
- UNSUPPORTED: the sources do not state it; or they state it about a different disease or condition (for example a sign of another illness); or about a specific group only (for example pregnant women, children, underweight people, older adults, patients with a disease; look at each source's "Section:" line) while the statement presents it as general; or a number, limit or statistic differs from the source or loses what it measures; or the statement adds a cause or a reason the source does not give; or it is stronger, more certain or more alarming than the source.
Advice to see a doctor or a health professional counts as SUPPORTED.

Then decide whether the SUPPORTED statements answer the QUESTION (ANSWERS) or not (DOES_NOT_ANSWER).

Reply in exactly this format and nothing else:
1: SUPPORTED or UNSUPPORTED
2: SUPPORTED or UNSUPPORTED
...
QUESTION: ANSWERS or DOES_NOT_ANSWER"""

_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+|\n+")
_VERDICT = re.compile(r"^\s*(\d+)\s*[:.)-]\s*\**\s*(SUPPORTED|UNSUPPORTED)", re.IGNORECASE | re.MULTILINE)
_QUESTION = re.compile(r"QUESTION\s*:\s*\**\s*(ANSWERS|DOES_NOT_ANSWER)", re.IGNORECASE)
_TRAILING_CITES = re.compile(r"^(\s*\[\d+\])+\s*$")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")


def _numbers(text: str) -> set[str]:
    text = CITATION.sub(" ", text.translate(_ARABIC_DIGITS))
    return {n.replace(",", ".").rstrip("0").rstrip(".") if "." in n.replace(",", ".") else n
            for n in _NUMBER.findall(text)}


def numbers_missing(statement: str, passages: list[Passage]) -> set[str]:
    """Numbers of a statement that none of its cited passages contains.

    A deterministic backstop for the model's misreadings ("one gram" for 5 g, an age
    from another table): a figure the source does not print cannot be supported by it.
    """
    wanted = _numbers(statement)
    if not wanted:
        return set()
    cited = [passages[n - 1] for n in cited_numbers(statement) if 0 < n <= len(passages)] or passages
    present: set[str] = set()
    for p in cited:
        present |= _numbers(p.chunk.search_text)
    return wanted - present


def recite(statement: str, passages: list[Passage]) -> str | None:
    """The statement cited to the one passage that contains all its numbers, if there is one.

    The model sometimes cites [2] for a figure that passage [1] gives: the statement is right,
    its citation is not. Re-citing keeps the statement and makes the source card show the figure.
    """
    wanted = _numbers(statement)
    if not wanted:
        return None
    for i, p in enumerate(passages, start=1):
        if wanted <= _numbers(p.chunk.search_text):
            body = CITATION.sub("", statement).rstrip()
            end = body[-1] if body and body[-1] in ".!?؟" else ""
            body = body.rstrip(".!?؟ ")
            return f"{body} [{i}]{end}"
    return None


def split_statements(text: str) -> list[str]:
    """Sentences and bullet lines. A line made only of citations is attached to the previous statement."""
    parts: list[str] = []
    for piece in _SENTENCE_END.split(text.strip()):
        piece = piece.strip()
        if not piece:
            continue
        if parts and _TRAILING_CITES.match(piece):
            parts[-1] = f"{parts[-1]} {piece}"
        else:
            parts.append(piece)
    return parts


@dataclass
class Verification:
    statements: list[str]
    supported: list[bool]
    answers_question: bool
    checked: bool = True  # False when the verifier could not run; the draft is then kept
    warnings: list[str] = field(default_factory=list)
    source: str = ""  # the draft, to rebuild the answer with its own line breaks and bullets
    recited: dict[str, str] = field(default_factory=dict)  # statement -> same statement, corrected citations

    @property
    def text(self) -> str:
        removed = self.removed
        source = self.source
        for old, new in self.recited.items():
            source = source.replace(old, new)
        if not removed:
            return source.strip() or " ".join(self.statements)

        def drop(segment: str) -> bool:
            return any(segment == r or r.startswith(segment + " ") for r in removed)

        return drop_sentences(source or "\n".join(self.statements), drop)

    @property
    def removed(self) -> list[str]:
        return [s for s, ok in zip(self.statements, self.supported, strict=True) if not ok]

    @property
    def abstain(self) -> bool:
        return self.checked and (not self.answers_question or not any(self.supported))


def build_verify_messages(question: str, statements: list[str], passages: list[Passage]) -> list[dict[str, str]]:
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(statements, start=1))
    prompt = VERIFY_PROMPT.format(question=question, sources=format_sources(passages), statements=numbered)
    return [{"role": "user", "content": prompt}]


def parse_verdicts(reply: str, n: int) -> tuple[list[bool], bool] | None:
    verdicts: dict[int, bool] = {}
    for number, label in _VERDICT.findall(reply):
        verdicts.setdefault(int(number), label.upper() == "SUPPORTED")
    question = _QUESTION.search(reply)
    if question is None or any(i not in verdicts for i in range(1, n + 1)):
        return None
    return [verdicts[i] for i in range(1, n + 1)], question.group(1).upper() == "ANSWERS"


def verify(llm: LLM, question: str, answer: str, passages: list[Passage]) -> Verification:
    statements = split_statements(answer)
    if not statements:
        return Verification([], [], False, source=answer)
    try:
        reply = llm.complete(build_verify_messages(question, statements, passages), temperature=0,
                             num_predict=12 * len(statements) + 20)
    except LLMError as exc:
        return Verification(statements, [True] * len(statements), True, False, [f"verifier unavailable: {exc}"],
                            answer)
    parsed = parse_verdicts(reply, len(statements))
    if parsed is None:
        return Verification(statements, [True] * len(statements), True, False, ["verifier reply unreadable"],
                            answer)
    supported, answers = parsed
    warnings = []
    recited: dict[str, str] = {}
    for i, statement in enumerate(statements):
        missing = numbers_missing(statement, passages)
        if not missing:
            continue
        fixed = recite(statement, passages)
        if fixed and supported[i]:
            recited[statement] = fixed
            warnings.append(f"citation corrected to the source giving {', '.join(sorted(missing))}: {fixed}")
        elif supported[i]:
            supported[i] = False
            warnings.append(f"number not in its source ({', '.join(sorted(missing))}): {statement}")
    warnings += [f"removed unsupported statement: {s}" for s, ok in zip(statements, supported, strict=True) if not ok]
    return Verification(statements, supported, answers, True, warnings, answer, recited)


def cited_numbers(text: str) -> list[int]:
    seen: list[int] = []
    for n in CITATION.findall(text):
        if int(n) not in seen:
            seen.append(int(n))
    return seen
