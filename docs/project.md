# MediBot: problem, objectives and requirements

## 1. Problem

People in Morocco look for health information in three languages: Arabic, French
and English. Much of what they find online is unreliable, out of date or
commercial. The trustworthy sources are long PDF guides from public-health bodies,
such as the WHO, the Moroccan Ministry of Health and the French HAS. They are often
written for health professionals and rarely in the reader's language.

A general chatbot answers fluently but from memory. It cannot say where an answer
comes from, and it invents facts when it doesn't know. In health that's a real risk.

## 2. Why RAG

Retrieval-Augmented Generation answers each question in four steps:
1. Find the relevant passages in a fixed set of trusted documents.
2. Let a language model write the answer **only from those passages**.
3. Show the document and page each statement comes from.
4. Say "I don't have reliable information" when no passage is relevant.

| | LLM alone | Fine-tuned LLM | **RAG** |
|---|---|---|---|
| Answers traceable to a source | no | no | **yes (document + page)** |
| Updating knowledge | retrain | retrain | **add a PDF, rebuild the index** |
| Can refuse when out of scope | weak | weak | **yes (evidence threshold)** |
| Cost on a student laptop | low | high | **low** |

## 3. Scope

- **Domain:** chronic diseases and prevention. That covers diabetes, high blood
  pressure, cardiovascular risk, nutrition, physical activity, overweight and obesity,
  and asthma. Since v2.3 also headaches and migraine, antibiotics and antimicrobial
  resistance, and using medicines safely.
- **Audience:** the general public. Answers are simplified. Documents written for
  professionals are marked as such in the data card and in the UI.
- **Out of scope:** diagnosis, prescriptions, doses, treatment changes and
  emergencies. Emergencies are redirected to 141 / 15 / 112.

## 4. Objectives

1. Answer questions in Arabic, French and English, in the language of the question,
   from documents in any of the three languages (cross-lingual retrieval).
2. Cite the document title, publisher and page for every answer.
3. Abstain instead of guessing when the documents don't cover the question.
4. Detect emergencies before anything else and give emergency numbers.
5. Measure all of the above on a fixed evaluation set and publish only measured
   numbers.

## 5. Requirements

### Functional
| ID | Requirement | Where |
|---|---|---|
| F1 | Questions in AR / FR / EN, language detected automatically | `language.py` |
| F2 | Retrieval over curated official documents | `retrieval/` |
| F3 | Answers grounded in retrieved passages, in the user's language | `generation/prompts.py` |
| F4 | Citations: document title, publisher, page | `schemas.Citation`, UI |
| F5 | Abstention when evidence is insufficient | `retriever.select`, `NO_ANSWER` |
| F6 | Emergency detection with Moroccan numbers | `safety/emergency_detector.py` |
| F7 | Conversation interface | `frontend/streamlit_app.py` |
| F8 | Short-term memory: follow-up questions are rewritten using the last exchanges | `RAGChain.rewrite` |
| F9 | Persistent memory: history survives a refresh or restart (SQLite, id in the URL) | `memory/store.py` |

### Non-functional
| | Requirement | How |
|---|---|---|
| Privacy | Questions never leave the machine | local Ollama LLM, local models, SQLite; no telemetry, no external fonts |
| Reliability | No invented sources | citations validated against the passages given to the LLM |
| Security | Resist prompt injection | input guard + rules in the system prompt + sources treated as data; no pickle loading |
| Measurability | Retrieval and answer metrics per language | `scripts/benchmark_retrieval.py`, `scripts/evaluate.py` |
| Maintainability | Small modules, typed config, unit tests with fakes | `src/medibot/*`, `tests/` |
| Reproducibility | Pinned dependency ranges, manifest with URLs, deterministic build | `pyproject.toml`, `data/sources.yaml`, Docker |
| Hardware | Runs on an RTX 2060 (6 GB) / 16 GB RAM laptop | 4B-parameter LLM on GPU via Ollama; embeddings and reranker on CPU or GPU |

## 6. Limits (read before using)

- MediBot is a student project. It is **not a medical device** and has not been
  validated by health professionals.
- It knows only its 20 documents. Absence of an answer means "not in the documents",
  not "not true".
- Small local language models can still misstate a passage. Always check the cited page.
