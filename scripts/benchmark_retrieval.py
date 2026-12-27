"""Compare embedding models and rerankers on the evaluation set (no LLM involved).

For each embedding model an index is built once and cached in artifacts/benchmarks/.
Reports Hit@1, Hit@4, MRR@20 and Precision@4 per language, plus the reranker
scores of answerable vs out-of-scope questions (used to set retrieval.min_score).

    python scripts/benchmark_retrieval.py
    python scripts/benchmark_retrieval.py --models intfloat/multilingual-e5-base --rerankers none
"""

from __future__ import annotations

import argparse
import json
import time

from medibot.config import EmbeddingConfig, RerankerConfig, load_settings
from medibot.evaluation.metrics import hit_at_k, load_questions, mean, precision_at_k, reciprocal_rank
from medibot.ingestion.pipeline import read_chunks
from medibot.retrieval.embeddings import SentenceTransformerEmbedder
from medibot.retrieval.reranker import CrossEncoderReranker
from medibot.retrieval.vector_store import VectorStore

PREFIXES = {  # query / passage prefixes each model family was trained with
    "intfloat/multilingual-e5": ("query: ", "passage: "),
}
DEFAULT_MODELS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "intfloat/multilingual-e5-small",
    "intfloat/multilingual-e5-base",
    "BAAI/bge-m3",
]
DEFAULT_RERANKERS = ["none", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "BAAI/bge-reranker-v2-m3"]


def embedding_config(model: str) -> EmbeddingConfig:
    q, p = next((v for k, v in PREFIXES.items() if model.startswith(k)), ("", ""))
    return EmbeddingConfig(model=model, query_prefix=q, passage_prefix=p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--rerankers", nargs="+", default=DEFAULT_RERANKERS)
    args = parser.parse_args()

    settings = load_settings()
    chunks = read_chunks(settings.paths.processed_dir / "chunks.jsonl")
    questions = load_questions(settings.paths.evaluation_dir / "questions.yaml")
    answerable = [q for q in questions if q.expect == "answer"]
    oos = [q for q in questions if q.expect == "no_evidence"]
    candidates_k, top_n = settings.retrieval.candidates, settings.retrieval.top_n

    out = settings.paths.reports_dir / f"retrieval_benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rerankers = {name: None if name == "none" else CrossEncoderReranker(RerankerConfig(model=name)) for name in args.rerankers}
    results = []
    for model in args.models:
        cache = settings.paths.index_dir.parent / "benchmarks" / model.replace("/", "__")
        embedder = SentenceTransformerEmbedder(embedding_config(model))
        t0 = time.perf_counter()
        if (cache / "index.faiss").exists():
            store = VectorStore.load(cache, model)
        else:
            store = VectorStore.build(chunks, embedder)
            store.save(cache)
        build_s = time.perf_counter() - t0

        for rr_name, reranker in rerankers.items():
            per_q, latencies, oos_scores, in_scores = [], [], [], []
            for q in answerable + oos:
                t = time.perf_counter()
                vec = embedder.embed_queries([q.question])[0]
                cands = store.search(vec, candidates_k)
                docs = [c.doc_id for c, _ in cands]
                top_score = None
                if reranker is not None:
                    scores = reranker.score(q.question, [c.text for c, _ in cands])
                    order = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)
                    docs = [docs[i] for i in order]
                    top_score = scores[order[0]]
                latencies.append((time.perf_counter() - t) * 1000)
                if q.expect == "no_evidence":
                    oos_scores.append(top_score)
                    continue
                in_scores.append(top_score)
                per_q.append({
                    "id": q.id, "language": q.language,
                    "hit@1": hit_at_k(docs, q.relevant_docs, 1),
                    "hit@4": hit_at_k(docs, q.relevant_docs, top_n),
                    "p@4": precision_at_k(docs, q.relevant_docs, top_n),
                    "mrr": reciprocal_rank(docs, q.relevant_docs),
                    "top_docs": docs[:top_n],
                })
            row = {"embedding": model, "reranker": rr_name, "index_build_s": round(build_s, 1),
                   "latency_ms": round(sum(latencies) / len(latencies), 1)}
            for lang in ["all", "ar", "fr", "en"]:
                sel = [r for r in per_q if lang == "all" or r["language"] == lang]
                for m in ["hit@1", "hit@4", "p@4", "mrr"]:
                    row[f"{lang}.{m}"] = mean([r[m] for r in sel])
            if reranker is not None:
                row["score_in_scope_min"] = round(min(in_scores), 3)
                row["score_in_scope_p10"] = round(sorted(in_scores)[len(in_scores) // 10], 3)
                row["score_oos_max"] = round(max(oos_scores), 3)
                row["score_oos"] = [round(s, 3) for s in oos_scores]
            row["misses"] = [r["id"] for r in per_q if r["hit@4"] == 0]
            results.append(row)
            out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")  # save as we go
            print(f"{model:62} {rr_name:45} all.mrr={row['all.mrr']} hit@1={row['all.hit@1']} hit@4={row['all.hit@4']} "
                  f"ar={row['ar.mrr']} fr={row['fr.mrr']} en={row['en.mrr']} {row['latency_ms']}ms", flush=True)

    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
