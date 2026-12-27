import numpy as np
import pytest

from medibot.config import load_settings
from medibot.evaluation.metrics import hit_at_k, key_fact_recall, precision_at_k, reciprocal_rank
from medibot.memory.store import ConversationStore
from medibot.retrieval.vector_store import VectorStore

from .conftest import CHUNKS, FakeEmbedder


def test_vector_store_roundtrip(tmp_path, store):
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path, "fake-embedder")
    assert len(loaded.chunks) == len(CHUNKS)
    q = FakeEmbedder().embed_queries(["salt per day"])[0]
    assert loaded.search(q, 1)[0][0].id == store.search(q, 1)[0][0].id


def test_vector_store_refuses_a_different_embedding_model(tmp_path, store):
    store.save(tmp_path)
    with pytest.raises(ValueError, match="rebuild"):
        VectorStore.load(tmp_path, "another-model")


def test_vector_store_files_are_not_pickles(tmp_path, store):
    store.save(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chunks.jsonl", "index.faiss", "meta.json"]


def test_retriever_ranks_the_relevant_passage_first(retriever):
    evidence, _ = retriever.retrieve("How much salt intake per day for adults?")
    assert evidence[0].chunk.id == "who:p1:c0"


def test_retriever_returns_no_evidence_for_unrelated_questions(retriever):
    evidence, ranked = retriever.retrieve("Who won the football world cup?")
    assert evidence == []
    assert ranked  # candidates exist, but none passed the threshold


def test_chain_answers_with_valid_citations(make_chain):
    chain, llm = make_chain()
    answer = chain.answer("How much salt intake per day for adults?")
    assert answer.status == "answered"
    assert answer.citations[0].doc_id == "who-healthy-diet"
    assert answer.citations[0].page == 1
    system = llm.answer_calls[-1][0]["content"]
    assert "English" in system and "NO_ANSWER" in system


def test_chain_answers_in_the_question_language(make_chain):
    chain, llm = make_chain()
    chain.answer("Combien de salt intake per day faut-il pour les adultes ?")
    assert "French" in llm.answer_calls[-1][0]["content"]


def test_chain_abstains_without_calling_the_llm_when_no_evidence(make_chain):
    chain, llm = make_chain()
    answer = chain.answer("Who won the football world cup?")
    assert answer.status == "no_evidence"
    assert llm.calls == []


def test_chain_turns_llm_abstention_into_fixed_message(make_chain):
    chain, _ = make_chain("NO_ANSWER")
    answer = chain.answer("How much salt intake per day for adults?", language="fr")
    assert answer.status == "no_evidence"
    assert "NO_ANSWER" not in answer.answer


def test_abstention_token_is_never_streamed(make_chain):
    chain, _ = make_chain("NO_ANSWER")
    tokens = [e["text"] for e in chain.stream("How much salt intake per day for adults?") if e["type"] == "token"]
    assert "NO_ANSWER" not in "".join(tokens)


def test_emergency_short_circuits_retrieval_and_llm(make_chain):
    chain, llm = make_chain()
    answer = chain.answer("My husband has chest pain and can't breathe")
    assert answer.status == "emergency"
    assert llm.calls == []


def test_dosage_request_is_refused(make_chain):
    chain, llm = make_chain()
    answer = chain.answer("How many mg of metformin should I take?")
    assert answer.status == "refused" and llm.calls == []


def test_follow_up_question_is_rewritten_with_history(make_chain):
    chain, _ = make_chain()
    history = [("How much salt should adults eat?", "Less than 5 g per day [1].")]
    answer = chain.answer("and for children?", history=history)
    assert answer.search_query == "How much salt should children eat per day?"


def test_stream_emits_tokens_then_done(make_chain):
    chain, _ = make_chain()
    events = list(chain.stream("How much salt intake per day for adults?"))
    types = [e["type"] for e in events]
    assert types[-1] == "done" and "token" in types
    assert "".join(e["text"] for e in events if e["type"] == "token").startswith("Adults")


def test_conversation_store_persists_and_returns_history(tmp_path):
    db = tmp_path / "m.db"
    store = ConversationStore(db)
    cid = store.create()
    store.add_message(cid, "user", "How much salt?")
    store.add_message(cid, "assistant", "Less than 5 g [1].", {"status": "answered"})
    reopened = ConversationStore(db)  # survives a restart
    assert reopened.list()[0]["title"] == "How much salt?"
    assert reopened.history_pairs(cid, 3) == [("How much salt?", "Less than 5 g [1].")]
    assert reopened.messages(cid)[1]["meta"] == {"status": "answered"}
    reopened.delete(cid)
    assert reopened.list() == []


def test_metrics():
    docs = ["a", "b", "c", "d"]
    assert hit_at_k(docs, {"c"}, 2) == 0 and hit_at_k(docs, {"c"}, 3) == 1
    assert precision_at_k(docs, {"a", "c"}, 4) == 0.5
    assert reciprocal_rank(docs, {"c"}) == pytest.approx(1 / 3)
    assert key_fact_recall("Moins de 5 g de sel", [["5 g", "5g"], ["sodium"]]) == 0.5


def test_env_overrides_settings():
    s = load_settings(environ={"MEDIBOT__LLM__MODEL": "llama3.2:3b", "MEDIBOT__RERANKER__ENABLED": "false"})
    assert s.llm.model == "llama3.2:3b" and s.reranker.enabled is False


def test_float_vectors_are_normalised(store):
    v = np.asarray(store.index.reconstruct(0))
    assert abs(float(np.linalg.norm(v)) - 1) < 1e-5


def test_english_search_query_only_for_french_and_arabic(make_chain):
    chain, llm = make_chain()
    cfg = chain.settings.retrieval
    original = cfg.translate_queries
    try:
        cfg.translate_queries = True
        assert chain.translate("How much salt per day?", "en") == []  # no LLM call for English
        assert chain.translate("Combien de sel par jour ?", "fr") == ["How much salt should children eat per day?"]
        cfg.translate_queries = False
        assert chain.translate("Combien de sel par jour ?", "fr") == []
    finally:
        cfg.translate_queries = original


def test_retrieve_keeps_each_passage_best_score_over_query_phrasings(retriever):
    single, _ = retriever.retrieve("salt")
    merged, ranked = retriever.retrieve("salt", ["sel"])
    assert {p.chunk.id for p in single} <= {p.chunk.id for p in ranked}
    assert len({p.chunk.id for p in ranked}) == len(ranked)  # no duplicates
