"""End-to-end evaluation of MediBot on data/evaluation/questions.yaml.

Measures, per question and aggregated per language:
- retrieval: Hit@1, Hit@k, Precision@k, MRR of the evidence passages
- answers: correct language, key-fact recall, citation precision (cited passages
  from a relevant document), share of answers with at least one citation
- abstention: answerable questions wrongly refused / out-of-scope questions
  wrongly answered
- faithfulness (optional, --judge MODEL): a local LLM judges whether each answer
  is supported by its cited passages. Small local judges are approximate: read the
  saved answers before trusting the number.
- latency (ms)
Results go to reports/eval_<llm>_<time>.json (+ .jsonl with every answer) and,
with --mlflow, to an MLflow run.

    python scripts/evaluate.py
    python scripts/evaluate.py --llm llama3.2:3b --judge mistral:7b --mlflow
    python scripts/evaluate.py --limit 6            # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import re
import time

from medibot.config import load_settings
from medibot.evaluation.metrics import (
    citation_precision,
    hit_at_k,
    key_fact_recall,
    load_questions,
    mean,
    precision_at_k,
    reciprocal_rank,
)
from medibot.factory import build_chain
from medibot.generation.llm import LLMConfig, OllamaLLM
from medibot.generation.prompts import format_sources
from medibot.language import detect_language

JUDGE_PROMPT = """You check a health assistant. Decide whether EVERY factual claim in the ANSWER is supported by the SOURCES.
Reply with one word: SUPPORTED, PARTIAL or UNSUPPORTED.

SOURCES:
{sources}

ANSWER:
{answer}

Verdict:"""


def judge(llm: OllamaLLM, answer: str, passages) -> float | None:
    sources = passages if isinstance(passages, str) else format_sources(passages)
    out = llm.complete([{"role": "user", "content": JUDGE_PROMPT.format(sources=sources, answer=answer)}],
                       num_predict=8, temperature=0)
    word = re.findall(r"[A-Z]+", out.upper())
    if not word:
        return None
    return {"SUPPORTED": 1.0, "PARTIAL": 0.5, "UNSUPPORTED": 0.0}.get(word[0])


def judge_existing(report_path: str, model: str) -> None:
    """Score faithfulness of a finished run with another model (e.g. one too big to share the GPU)."""
    from pathlib import Path

    if not model:
        raise SystemExit("--judge MODEL is required with --judge-file")
    settings = load_settings()
    llm = OllamaLLM(LLMConfig(**{**settings.llm.model_dump(), "model": model}))
    report_file = Path(report_path)
    rows = [json.loads(line) for line in report_file.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row.get("cited_sources"):
            row["faithfulness"] = judge(llm, row["answer"], row["cited_sources"])
            print(f"{row['id']:32} {row['faithfulness']}", flush=True)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["judge"] = model
    for scope in ["ar", "fr", "en", None]:
        sel = [r for r in rows if r.get("faithfulness") is not None and (scope is None or r["language"] == scope)]
        target = report["overall"] if scope is None else report["per_language"][scope]
        target["faithfulness"] = mean([r["faithfulness"] for r in sel])
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report_file.with_suffix(".jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"overall": report["overall"]["faithfulness"],
                      **{k: v["faithfulness"] for k, v in report["per_language"].items()}}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--llm", help="Ollama model to evaluate (default: settings)")
    p.add_argument("--judge", help="Ollama model used as faithfulness judge")
    p.add_argument("--limit", type=int, help="only the first N questions of each kind")
    p.add_argument("--mlflow", action="store_true")
    p.add_argument("--judge-file", help="only add faithfulness scores (--judge) to an existing eval_*.json report")
    args = p.parse_args()
    if args.judge_file:
        return judge_existing(args.judge_file, args.judge)

    settings = load_settings()
    if args.llm:
        settings.llm.model = args.llm
    chain = build_chain(settings)
    if not chain.llm.is_ready():
        raise SystemExit(f"Ollama model {settings.llm.model!r} not available: ollama pull {settings.llm.model}")
    judge_llm = OllamaLLM(LLMConfig(**{**settings.llm.model_dump(), "model": args.judge})) if args.judge else None
    k = settings.retrieval.top_n

    questions = load_questions(settings.paths.evaluation_dir / "questions.yaml")
    if args.limit:
        questions = ([q for q in questions if q.expect == "answer"][: args.limit]
                     + [q for q in questions if q.expect != "answer"][: max(1, args.limit // 3)])
    rows = []
    for i, q in enumerate(questions, 1):
        answer = chain.answer(q.question)
        latency = answer.timings_ms.get("total", 0.0)
        evidence = chain.retrieve_only(q.question)  # same passages the answer was built from (deterministic)
        docs = [p.chunk.doc_id for p in evidence]
        cited_docs = [c.doc_id for c in answer.citations] if answer.status == "answered" else []
        row = {
            "id": q.id, "topic": q.topic, "language": q.language, "expect": q.expect, "question": q.question,
            "status": answer.status, "answer": answer.answer,
            "citations": [f"{c.doc_id} p{c.page}" for c in answer.citations],
            "evidence_docs": docs, "latency_ms": round(latency), "generation_ms": answer.timings_ms.get("generation"),
        }
        if q.expect == "answer":
            answered = answer.status == "answered"
            row.update({
                "hit@1": hit_at_k(docs, q.relevant_docs, 1), f"hit@{k}": hit_at_k(docs, q.relevant_docs, k),
                f"p@{k}": precision_at_k(docs, q.relevant_docs, k), "mrr": reciprocal_rank(docs, q.relevant_docs),
                "answered": float(answered),
                "language_ok": float(detect_language(answer.answer, "en") == q.language) if answered else None,
                "key_facts": key_fact_recall(answer.answer, q.key_facts) if answered else None,
                "citation_precision": citation_precision(cited_docs, q.relevant_docs) if answered else None,
                "has_citation": float(bool(re.search(r"\[\d+\]", answer.answer))) if answered else None,
            })
            if answered:
                cited = [evidence[n - 1] for n in sorted({int(x) for x in re.findall(r"\[(\d+)\]", answer.answer)})
                         if 0 < n <= len(evidence)] or evidence
                row["cited_sources"] = format_sources(cited)  # kept so the judge can run later (--judge-file)
                if judge_llm:
                    row["faithfulness"] = judge(judge_llm, answer.answer, cited)
        else:
            row["correct_abstention"] = float(answer.status == "no_evidence")
        rows.append(row)
        print(f"[{i}/{len(questions)}] {q.id:32} {answer.status:12} {row['latency_ms']:>6} ms  "
              f"{answer.answer[:70]!r}", flush=True)

    def summary(sel):
        ans = [r for r in sel if r["expect"] == "answer"]
        oos = [r for r in sel if r["expect"] != "answer"]
        out = {"n_answerable": len(ans), "n_out_of_scope": len(oos)}
        for m in ["hit@1", f"hit@{k}", f"p@{k}", "mrr", "answered", "language_ok", "key_facts",
                  "citation_precision", "has_citation", "faithfulness"]:
            out[m] = mean([r.get(m) for r in ans])
        out["correct_abstention"] = mean([r["correct_abstention"] for r in oos])
        lat = sorted(r["latency_ms"] for r in sel)
        out["latency_ms_median"] = lat[len(lat) // 2] if lat else None
        out["latency_ms_p90"] = lat[int(len(lat) * 0.9)] if lat else None
        return out

    report = {
        "llm": settings.llm.model, "embedding": settings.embeddings.model,
        "reranker": settings.reranker.model if settings.reranker.enabled else None,
        "min_score": settings.retrieval.min_score, "top_n": k, "judge": args.judge,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "overall": summary(rows),
        "per_language": {lang: summary([r for r in rows if r["language"] == lang]) for lang in ["ar", "fr", "en"]},
    }
    out_dir = settings.paths.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{settings.llm.model.replace(':', '-')}_{time.strftime('%Y%m%d_%H%M%S')}"
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / f"{stem}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"saved {out_dir / stem}.json")

    if args.mlflow:
        import mlflow

        mlflow.set_experiment("medibot")
        with mlflow.start_run(run_name=stem):
            mlflow.log_params({k_: v for k_, v in report.items() if k_ not in ("overall", "per_language")})
            for scope, vals in [("all", report["overall"])] + list(report["per_language"].items()):
                mlflow.log_metrics({f"{scope}.{m}": v for m, v in vals.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(out_dir / f"{stem}.json"))
            mlflow.log_artifact(str(out_dir / f"{stem}.jsonl"))


if __name__ == "__main__":
    main()
