"""Evaluate conversation memory: are follow-up questions understood in context?

For every follow-up turn of data/evaluation/followups.yaml:
  resolved     the rewritten search question names the conversation's subject
  hit@4 (raw)  a relevant passage is retrieved from the follow-up as typed ("and for children?")
  hit@4 (rw)   ...and from the rewritten question: the gain is what memory brings
  answered     MediBot gave an answer (not "no reliable information")
  language     the answer is in the language of the question

Needs Ollama running (the rewrite and the answers use the LLM).

    python scripts/evaluate_followups.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import yaml

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medibot.config import get_settings  # noqa: E402
from medibot.evaluation.metrics import mean  # noqa: E402
from medibot.factory import build_chain  # noqa: E402
from medibot.language import detect_language  # noqa: E402


def main() -> None:
    settings = get_settings()
    conversations = yaml.safe_load((settings.paths.evaluation_dir / "followups.yaml").read_text(encoding="utf-8"))
    chain = build_chain(settings)
    rows = []
    for conv in conversations["conversations"]:
        history: list[tuple[str, str]] = []
        lang = detect_language(conv["turns"][0]["question"])
        for i, turn in enumerate(conv["turns"]):
            question = turn["question"]
            answer = chain.answer(question, history[-settings.memory.history_turns:], lang)
            if i > 0:
                rewritten = answer.search_query or question
                raw = chain.retriever.retrieve(question)[0]
                rw = chain.retriever.retrieve(rewritten)[0]
                relevant = set(turn["relevant_docs"])
                row = {
                    "id": f"{conv['id']}#{i}", "language": lang, "question": question, "rewritten": rewritten,
                    "resolved": any(w.lower() in rewritten.lower() for w in turn["resolves"]),
                    "hit_raw": any(p.chunk.doc_id in relevant for p in raw),
                    "hit_rewritten": any(p.chunk.doc_id in relevant for p in rw),
                    "status": answer.status,
                    "language_ok": detect_language(answer.answer, lang) == lang,
                    "answer": answer.answer,
                }
                rows.append(row)
                print(f"{row['id']:28s} resolved={row['resolved']!s:5} raw={row['hit_raw']!s:5} "
                      f"rw={row['hit_rewritten']!s:5} {answer.status:11s} | {rewritten}")
            history.append((question, answer.answer))

    summary = {
        "follow_ups": len(rows),
        "resolved": mean([r["resolved"] for r in rows]),
        "hit_at_4_raw": mean([r["hit_raw"] for r in rows]),
        "hit_at_4_rewritten": mean([r["hit_rewritten"] for r in rows]),
        "answered": mean([r["status"] == "answered" for r in rows]),
        "language_ok": mean([r["language_ok"] for r in rows]),
    }
    print("\n" + json.dumps(summary, indent=2))
    out = settings.paths.reports_dir / f"followups_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
