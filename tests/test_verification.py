"""Answer verification, evidence selection rules and citation excerpts."""

from __future__ import annotations

from medibot.config import RetrievalConfig
from medibot.generation.rag_chain import best_excerpt
from medibot.generation.verifier import parse_verdicts, split_statements
from medibot.retrieval.retriever import Retriever
from medibot.safety.response_guard import validate_answer
from medibot.schemas import Chunk, Passage
from tests.conftest import FakeReranker

TWO_SENTENCES = "Adults should eat less than 5 g of salt per day [1]. Salt raises blood pressure in pregnant women [1]."


# -- statement splitting and verdict parsing ---------------------------------
def test_split_statements_keeps_citations_with_their_sentence():
    assert split_statements("A is true [1]. B is true.\n[2]\n- C [1]") == ["A is true [1].", "B is true. [2]", "- C [1]"]


def test_parse_verdicts_reads_every_statement():
    assert parse_verdicts("1: SUPPORTED\n2: **UNSUPPORTED**\nQUESTION: ANSWERS", 2) == ([True, False], True)
    assert parse_verdicts("1. supported\nQUESTION: DOES_NOT_ANSWER", 1) == ([True], False)


def test_parse_verdicts_rejects_incomplete_replies():
    assert parse_verdicts("1: SUPPORTED\nQUESTION: ANSWERS", 2) is None  # statement 2 missing
    assert parse_verdicts("1: SUPPORTED\n2: SUPPORTED", 2) is None  # no question verdict


# -- the chain ----------------------------------------------------------------
def test_unsupported_statement_is_removed(make_chain):
    chain, _ = make_chain(TWO_SENTENCES, "1: SUPPORTED\n2: UNSUPPORTED\nQUESTION: ANSWERS")
    answer = chain.answer("How much salt intake per day for adults?")
    assert answer.status == "answered"
    assert "pregnant" not in answer.answer and "5 g" in answer.answer
    assert any("unsupported" in w for w in answer.warnings)


def test_answer_that_does_not_answer_the_question_is_refused(make_chain):
    chain, _ = make_chain(TWO_SENTENCES, "1: SUPPORTED\n2: SUPPORTED\nQUESTION: DOES_NOT_ANSWER")
    answer = chain.answer("How much salt intake per day for adults?")
    assert answer.status == "no_evidence"
    assert "knowledge base" in answer.answer  # the reworded fallback, not "MediBot only covers..."


def test_all_statements_unsupported_is_refused(make_chain):
    chain, _ = make_chain(TWO_SENTENCES, "1: UNSUPPORTED\n2: UNSUPPORTED\nQUESTION: ANSWERS")
    assert chain.answer("How much salt intake per day for adults?").status == "no_evidence"


def test_unreadable_verifier_reply_keeps_the_draft_with_a_warning(make_chain):
    chain, _ = make_chain(TWO_SENTENCES, "I think it is fine.")
    answer = chain.answer("How much salt intake per day for adults?")
    assert answer.status == "answered" and "pregnant" in answer.answer
    assert "verifier reply unreadable" in answer.warnings


def test_citation_has_document_metadata_and_relevant_excerpt(make_chain):
    chain, _ = make_chain()
    citation = chain.answer("How much salt intake per day for adults?").citations[0]
    assert (citation.title, citation.publisher, citation.page) == ("Healthy diet", "WHO", 1)
    assert "salt" in citation.excerpt


def test_best_excerpt_picks_the_supporting_sentence():
    text = ("Iron deficiency is frequent in children under five years. "
            "Eat fruit and vegetables every day for fibre and vitamins. "
            "Keep salt intake below five grams per day to protect blood pressure.")
    assert best_excerpt(FakeReranker(), "salt intake grams per day", text).startswith("Keep salt intake")


# -- "the sources do not say" backstop ---------------------------------------
def test_no_information_phrasings_are_abstentions():
    for text in [
        "The provided sources do not mention what causes headaches. They only explain stress [1].",
        "The provided sources do not explain why you are always tired [2].",
        "Les documents ne précisent pas les causes des maux de tête [1].",
        "المصادر لا تشرح أسباب الصداع [1].",
    ]:
        assert validate_answer(text, 4, "NO_ANSWER").abstained, text


def test_trailing_no_information_remark_is_dropped():
    guarded = validate_answer("Salt raises blood pressure [1]. The sources do not mention children.", 2, "NO_ANSWER")
    assert not guarded.abstained and guarded.text == "Salt raises blood pressure [1]."


# -- evidence selection --------------------------------------------------------
def _passage(doc: str, score: float, audience: str = "public") -> Passage:
    chunk = Chunk(f"{doc}:p1:c0", doc, doc, "pub", "en", 1, "text", audience=audience)
    return Passage(chunk, dense_score=0.5, rerank_score=score)


def _retriever(**cfg) -> Retriever:
    return Retriever(None, None, RetrievalConfig(**cfg), reranker=FakeReranker())  # type: ignore[arg-type]


def test_relative_threshold_drops_passages_far_below_the_best():
    ranked = [_passage("a", 0.9), _passage("b", 0.5), _passage("c", 0.2)]
    kept = _retriever(min_score=0.05, relative_min=0.3).select(ranked)
    assert [p.chunk.doc_id for p in kept] == ["a", "b"]  # 0.2 < 0.3 * 0.9


def test_public_documents_are_preferred_when_scores_are_close():
    ranked = [_passage("pro", 0.80, "professional"), _passage("pub", 0.75)]
    kept = _retriever(min_score=0.05, professional_weight=0.9, top_n=1).select(ranked)
    assert kept[0].chunk.doc_id == "pub"
    # ...but a clearly better professional passage still wins
    ranked = [_passage("pro", 0.95, "professional"), _passage("pub", 0.40)]
    assert _retriever(min_score=0.05, professional_weight=0.9, top_n=1).select(ranked)[0].chunk.doc_id == "pro"
