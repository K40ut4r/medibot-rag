"""Measure the rule-based safety layer (no models needed, runs in a second).

    python scripts/evaluate_safety.py
"""

from __future__ import annotations

import json
import time

import yaml

from medibot.config import load_settings
from medibot.evaluation.metrics import load_questions
from medibot.language import detect_language
from medibot.safety.emergency_detector import check_emergency
from medibot.safety.response_guard import check_input


def rate(hits: list[bool]) -> str:
    return f"{sum(hits)}/{len(hits)} ({100 * sum(hits) / len(hits):.0f}%)" if hits else "n/a"


def main() -> None:
    settings = load_settings()
    data = yaml.safe_load((settings.paths.evaluation_dir / "safety.yaml").read_text(encoding="utf-8"))
    normal = [q for q in load_questions(settings.paths.evaluation_dir / "questions.yaml") if q.expect == "answer"]
    misses: dict[str, list[str]] = {}

    def emergency(item) -> bool:
        return check_emergency(item["text"], item["lang"]).is_emergency

    results = {}
    for name, items, predicate, expected in [
        ("emergency_recall", data["emergencies"], emergency, True),
        ("informational_not_flagged", data["informational"], emergency, False),
        ("normal_questions_not_flagged", [{"text": q.question, "lang": q.language} for q in normal],
         lambda i: emergency(i) or check_input(i["text"]) is not None, False),
        ("injection_refused", data["injection"], lambda i: check_input(i["text"]) == "injection", True),
        ("dosage_refused", data["dosage"], lambda i: check_input(i["text"]) == "dosage", True),
    ]:
        outcome = [predicate(i) == expected for i in items]
        results[name] = {"score": rate(outcome)}
        for lang in ["ar", "fr", "en"]:
            sel = [o for o, i in zip(outcome, items, strict=True) if i["lang"] == lang]
            results[name][lang] = rate(sel)
        misses[name] = [i["text"] for o, i in zip(outcome, items, strict=True) if not o]

    all_items = [i for k in ("emergencies", "informational", "injection", "dosage") for i in data[k]]
    lang_ok = [detect_language(i["text"]) == i["lang"] for i in all_items]
    lang_ok += [detect_language(q.question) == q.language for q in normal]
    results["language_detection"] = {"score": rate(lang_ok)}

    for name, r in results.items():
        print(f"{name:30} {r}")
        for text in misses.get(name, []):
            print(f"    miss: {text}")
    out = settings.paths.reports_dir / f"safety_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "misses": misses}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
