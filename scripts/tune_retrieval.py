"""Tune the evidence-selection rules on the evaluation set.

Step 1 (slow, once): rerank the candidates of every evaluation question and save all scores.
Step 2 (instant): replay the selection rule with many parameter combinations.

For each combination we report, on the answerable questions:
  hit       a selected passage comes from a relevant document
  doc_prec  fraction of selected passages that come from a relevant document
and on the out-of-scope questions:
  refused   nothing was selected (MediBot will say it has no reliable information)

    python scripts/tune_retrieval.py            # uses saved scores if present
    python scripts/tune_retrieval.py --rescore  # recompute the scores
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medibot.config import get_settings  # noqa: E402
from medibot.evaluation.metrics import load_questions, mean  # noqa: E402
from medibot.retrieval.retriever import Retriever  # noqa: E402

CACHE = ROOT / "artifacts" / "tuning" / "candidates.json"


def rescore() -> list[dict]:
    from medibot.factory import build_retriever

    settings = get_settings()
    retriever = build_retriever(settings)
    rows = []
    for q in load_questions(settings.paths.evaluation_dir / "questions.yaml"):
        ranked = retriever.rerank(q.question, retriever.candidates(q.question))
        rows.append({
            "id": q.id, "language": q.language, "expect": q.expect, "relevant": sorted(q.relevant_docs),
            "candidates": [p.to_dict() for p in ranked],
        })
        print(f"{q.id:32s} best {ranked[0].score:.3f}")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def replay(rows: list[dict], **params) -> dict:
    from medibot.schemas import Passage

    settings = get_settings()
    cfg = settings.retrieval.model_copy(update=params)
    retriever = Retriever(store=None, embedder=None, cfg=cfg, reranker=True)  # type: ignore[arg-type]
    hit, prec, refused, n_sel = [], [], [], []
    for row in rows:
        selected = retriever.select([Passage.from_dict(c) for c in row["candidates"]])
        if row["expect"] == "answer":
            docs = [p.chunk.doc_id for p in selected]
            hit.append(float(any(d in row["relevant"] for d in docs)))
            prec.append(mean([float(d in row["relevant"]) for d in docs]) if docs else 0.0)
            n_sel.append(len(selected))
        else:
            refused.append(float(not selected))
    return {**params, "hit": mean(hit), "doc_prec": mean(prec), "refused": mean(refused), "n": mean(n_sel)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    rows = rescore() if args.rescore or not CACHE.exists() else json.loads(CACHE.read_text(encoding="utf-8"))
    n_answer = sum(r["expect"] == "answer" for r in rows)
    print(f"\n{n_answer} answerable, {len(rows) - n_answer} out-of-scope questions\n")

    results = [
        replay(rows, min_score=m, relative_min=r, professional_weight=w, meta_section_weight=x)
        for m, r, w, x in itertools.product([0.03, 0.05, 0.06, 0.08, 0.1, 0.15], [0.0, 0.2, 0.3, 0.4],
                                            [1.0, 0.9, 0.8], [1.0, 0.6])
    ]
    print(f"{'min':>5} {'rel':>4} {'prof_w':>6} {'meta_w':>6} | {'hit':>5} {'doc_prec':>8} {'refused':>7} {'n_sel':>5}")
    for r in sorted(results, key=lambda r: (-r["refused"], -r["hit"], -r["doc_prec"]))[:30]:
        print(f"{r['min_score']:5.2f} {r['relative_min']:4.1f} {r['professional_weight']:6.1f} "
              f"{r['meta_section_weight']:6.1f} | "
              f"{r['hit']:5.3f} {r['doc_prec']:8.3f} {r['refused']:7.3f} {r['n']:5.2f}")
    out = CACHE.parent / "grid.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nfull grid: {out}")
    # Per-question view of the out-of-scope questions: what still gets through?
    print("\nbest score per out-of-scope question:")
    for row in rows:
        if row["expect"] != "answer":
            c = row["candidates"][0]
            print(f"  {row['id']:30s} {c['rerank_score']:.3f} {c['chunk']['doc_id']} p{c['chunk']['page']}")
    print("\nlowest best-score among answerable questions:")
    best = sorted((r["candidates"][0]["rerank_score"], r["id"]) for r in rows if r["expect"] == "answer")
    for s, i in best[:8]:
        print(f"  {i:30s} {s:.3f}")


if __name__ == "__main__":
    main()
