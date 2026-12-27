# 💜 MediBot: a multilingual health information assistant (RAG)

MediBot answers health questions in **Arabic, French and English** using only a
curated set of official public-health documents (WHO, the Moroccan Ministry of
Health, HAS, and others). Every answer cites the **document and page** it comes
from. MediBot says so when the documents don't cover a question, and it
recognises emergencies and gives Moroccan emergency numbers (141 / 15 / 112).
Everything runs **locally**: a small LLM through Ollama, local embedding models,
and SQLite.

**🌐 Live demo: [medibot-rag-k.streamlit.app](https://medibot-rag-k.streamlit.app/)**.
The public demo runs on Streamlit Community Cloud without a GPU: the same documents
and retrieval models (8-bit ONNX), with Google's Gemini API writing the answers.
Your question and the matching passages are therefore sent to Google, so don't type
anything that identifies you. It answers a little fewer questions than the local
setup and takes about twice as long ([docs/deployment.md](docs/deployment.md),
[evaluation §5d](docs/evaluation.md)). After 12 hours without visitors it sleeps, and
the next visit takes a few minutes to start.

> ⚠️ Student project (ISMAGI, AI Engineering). It provides general information. It is
> **not** a medical device and **not** a substitute for professional medical advice.

| Home | Answer with sources (Arabic follow-up) |
|---|---|
| ![MediBot home](docs/screenshots/home.jpg) | ![MediBot chat](docs/screenshots/chat.jpg) |

## Highlights

- **Cross-lingual RAG.** Ask in Arabic and get answers from French or English
  guidelines, written back in Arabic.
- **Retrieval:** multilingual embeddings + BM25 keywords, FAISS, then a cross-encoder
  reranker; passages carry their section heading, reference lists are dropped.
- **Abstains instead of guessing**, in three ways:
  - evidence thresholds on reranker scores (absolute, and relative to the best passage);
  - a `NO_ANSWER` protocol with the LLM;
  - **answer verification:** each statement is checked against the passage it cites
    (same condition, same group of people, not stronger than the source); unsupported
    statements are removed, and every number must be printed in the cited source.
- **Transparent citations:** `[n]` markers are validated against the passages actually
  retrieved, show the document on hover, and jump to a source card with the
  organisation, year, page, a link to the PDF page and the supporting excerpt.
- **Public sources first:** documents written for the public are preferred over
  professional ones when equally relevant, and professional ones are labelled.
- **Safety layer before the LLM:**
  - multilingual emergency detection (including Darija);
  - prompt-injection and dosage-request refusals.
- **Memory:**
  - follow-up questions are rewritten using the conversation ("and for children?");
  - history is persisted in SQLite and survives a refresh.
- **Measured, not claimed:** retrieval and answer metrics per language on a
  97-question evaluation set: 27 topics × 3 languages plus 16 out-of-scope questions (see [docs/evaluation.md](docs/evaluation.md)).

## Architecture

```
PDFs ─► PyMuPDF ─► clean (NFKC, RTL fix, headers) ─► chunk (page-bound) ─► embeddings ─► FAISS
                                                                                          │
question ─► language ─► emergency? ─► injection/dosage? ─► rewrite follow-up ─► search ◄──┘
         ─► rerank ─► evidence ≥ threshold? ─► LLM (Ollama) ─► validate citations ─► answer + sources
```

The full diagram and the design decisions are in [docs/architecture.md](docs/architecture.md).
The problem statement and requirements are in [docs/project.md](docs/project.md),
and the sources and processing in [docs/data_card.md](docs/data_card.md).

## Quick start (Windows, local)

Requirements: Python 3.10–3.12, [Ollama](https://ollama.com), and about 4 GB of disk
for the models. Tested on an RTX 2060 (6 GB) with 16 GB RAM.

```powershell
# 1. environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. language model
ollama pull qwen3.5:4b

# 3. documents + index (downloads the 20 PDFs from the publishers' sites)
python scripts/download_corpus.py
python scripts/build_index.py

# 4. run: API, then UI (two terminals)
uvicorn medibot.api.main:app --port 8000
streamlit run frontend/streamlit_app.py
```

Open http://localhost:8501.

### With Docker

```powershell
ollama serve            # on the host, uses the GPU
docker compose run --rm api sh -c "python scripts/download_corpus.py && python scripts/build_index.py"
docker compose up
```

## Configuration

All settings are in [`configs/settings.yaml`](configs/settings.yaml). Any value can
be overridden with an environment variable `MEDIBOT__<SECTION>__<KEY>`:

```powershell
$env:MEDIBOT__LLM__MODEL = "llama3.2:3b"        # another Ollama model
$env:MEDIBOT__RERANKER__ENABLED = "false"       # faster, less precise
$env:MEDIBOT__EMBEDDINGS__DEVICE = "cuda"       # needs a CUDA build of PyTorch
```

## Evaluation

```powershell
python scripts/benchmark_retrieval.py   # compare embedding models and rerankers
python scripts/evaluate.py              # end-to-end: retrieval, answers, abstention, latency
python scripts/evaluate.py --judge mistral:7b --mlflow
python scripts/tune_retrieval.py        # evidence-selection rules over a parameter grid
python scripts/evaluate_followups.py    # conversation memory on follow-up questions
python scripts/evaluate_safety.py       # emergency detection and refusals
pytest                                  # unit tests (no models needed)
```

### Results (development set, measured 2026-12-27 on an RTX 2060)

| | All | Arabic | French | English |
|---|---|---|---|---|
| Relevant document in top 4 passages | 0.99 | 1.00 | 1.00 | 0.96 |
| MRR | 0.98 | 0.96 | 1.00 | 0.96 |
| Answer in the question's language | 1.00 | 1.00 | 1.00 | 1.00 |
| Answers with a citation | 1.00 | 1.00 | 1.00 | 1.00 |
| Citation precision | 0.97 | 0.93 | 0.99 | 0.99 |
| Faithfulness (mistral:7b judge) | 0.94 | 0.94 | 0.94 | 0.92 |
| Out-of-scope questions refused | 16/16 | 5/5 | 6/6 | 5/5 |

- 95% of answerable questions are answered; the refusals are read one by one in
  [docs/evaluation.md](docs/evaluation.md) §5b–5c (diabetes symptoms appear only in a
  professional guide).
- Median latency is 10.2 s per answer (verification included): 8.0 s in English, about
  11 s in French and Arabic, which are also searched with an English translation.
- Follow-up questions ("and for children?"): the subject was resolved in 13/13, and
  retrieval found a relevant document in 0.92 of them, against 0.62 without rewriting.

Safety layer, on phrasings it was not written against (first run):
- emergencies detected: 18/20;
- normal questions falsely flagged: 0/48;
- injection attempts refused: 7/8;
- dosage requests refused: 7/8.

The set is small: 97 questions written by the author, with no held-out split (41 were
added after two user reviews and the v2.3 documents), so treat these as development numbers. Reading the answers also found a real failure mode: an
on-topic passage misattributed by the 4B model. The full tables, the model comparison,
and every error found are in [docs/evaluation.md](docs/evaluation.md).

## Project structure

```
configs/settings.yaml        all tunable parameters
data/sources.yaml            document manifest (title, publisher, year, language, URL, licence)
data/evaluation/             evaluation questions (AR / FR / EN + out-of-scope)
src/medibot/
  ingestion/                 loader, cleaner, chunker
  retrieval/                 embeddings, vector_store (FAISS), reranker, retriever
  generation/                llm (Ollama), prompts, rag_chain
  safety/                    emergency_detector, response_guard
  memory/                    SQLite conversation store
  evaluation/                metrics
  api/                       FastAPI app
frontend/                    Streamlit UI
scripts/                     download_corpus, build_index, benchmark_retrieval, evaluate
tests/                       pytest suite with fake embedder / LLM
docs/                        project, data card, architecture, evaluation
```

## Limitations

- The knowledge base has 20 documents. Six are written for professionals, and only
  3 are in Arabic. Mental health is still not covered.
- A 4B-parameter local model can still misstate a passage, and the verifier is the
  same model checking itself. A verified citation doesn't make a statement medically
  correct. Check the cited page.
- Emergency detection is rule-based. It covers common phrasings, not all of them.
  It errs on the side of showing the numbers.

## Author

**Kaoutar MEZOUAHI**, AI Engineering student at ISMAGI ·
[GitHub](https://github.com/K40ut4r) · [LinkedIn](https://www.linkedin.com/in/kaoutar-m-0406a923b/)
