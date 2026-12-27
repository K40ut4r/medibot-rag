# Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline (scripts/build_index.py)"]
    A[PDFs + sources.yaml] --> B[loader<br/>PyMuPDF per page,<br/>headings by font]
    B --> C[cleaner<br/>NFKC, RTL fix, headers,<br/>URLs, manual corrections]
    C --> D[chunker<br/>≤900 chars, page- and<br/>section-bound; no refs/TOC]
    D --> E[multilingual<br/>embeddings]
    E --> F[(FAISS index<br/>+ chunks.jsonl + meta.json)]
  end
  subgraph Online["Online (RAGChain)"]
    Q[question] --> L[detect language]
    L --> S{emergency?}
    S -- yes --> SE[emergency numbers<br/>141 / 15 / 112]
    S -- no --> G{injection or<br/>dosage request?}
    G -- yes --> GR[fixed refusal]
    G -- no --> R[rewrite follow-up<br/>with memory]
    R --> V[dense top 20 + BM25 top 10<br/>FR/AR: + English query]
    F --> V
    V --> X[cross-encoder<br/>rerank]
    X --> T{score ≥ threshold<br/>and ≥ 30% of best?}
    T -- no --> NA[“not enough reliable information”]
    T -- yes --> M[LLM via Ollama<br/>answer only from sources]
    M --> C2[validate citations /<br/>detect NO_ANSWER]
    C2 --> VF{verify each statement<br/>against its source}
    VF -- none supported /<br/>does not answer --> NA
    VF -- supported statements --> OUT[answer + sources<br/>+ supporting excerpts]
  end
  OUT --> API[FastAPI<br/>NDJSON stream] --> UI[Streamlit UI]
  API <--> DB[(SQLite<br/>history)]
```

## Modules

| Path | Role |
|---|---|
| `src/medibot/config.py` | typed settings from `configs/settings.yaml`, overridable with `MEDIBOT__SECTION__KEY` |
| `ingestion/loader.py` | manifest, per-page extraction, heading detection from font size and bold |
| `ingestion/cleaner.py` | normalisation, noise removal, manifest corrections of extraction errors |
| `ingestion/chunker.py` | page- and section-bound, sentence-aware chunks carrying their section heading; drops reference lists and tables of contents |
| `retrieval/embeddings.py` | Sentence-Transformers wrapper (bge-m3; prefixes only for models that need them) |
| `retrieval/vector_store.py` | FAISS `IndexFlatIP` plus JSONL; no pickle; refuses an index built with another model |
| `retrieval/reranker.py` | cross-encoder relevance, 0–1 |
| `retrieval/lexical.py` | BM25 keyword search (no dependency) and comparison-question splitting |
| `retrieval/retriever.py` | dense + keyword candidates, rerank, absolute and relative thresholds, priority (public audience, content over scope/method sections), per-document cap |
| `generation/llm.py` | Ollama HTTP client, streaming, `think: false` |
| `generation/prompts.py` | system prompt, fixed messages in three languages, query rewriting prompt |
| `generation/verifier.py` | second LLM pass: each statement checked against its cited source; deterministic number check with re-citation |
| `generation/rag_chain.py` | the online pipeline as an event stream; picks the supporting excerpt of each source |
| `safety/emergency_detector.py` | rule-based, AR / FR / EN plus Darija; separates questions *about* a topic from situations |
| `safety/response_guard.py` | injection and dosage refusals; citation validation |
| `memory/store.py` | SQLite conversations and messages |
| `api/main.py` | FastAPI: `/health`, `/sources`, `/chat`, `/chat/stream`, `/conversations` |
| `frontend/streamlit_app.py` | UI: Home (chat), Health Resources, History, Settings |

## Design decisions

- **Rules before the LLM for safety.** The emergency and refusal checks are
  deterministic and run before retrieval. They can't be argued with, they're
  testable, and they cost nothing.
- **Three layers of evidence.**
  1. The cross-encoder score decides whether any passage is relevant (absolute
     threshold, and at least 30% of the best passage's score). If none is, MediBot
     abstains without calling the LLM.
  2. The LLM can still answer `NO_ANSWER` when the passages are on topic but don't
     contain the answer.
  3. **A citation is not proof.** After drafting, a second, narrow LLM call checks
     every statement against the passage it cites: same condition, same group of
     people, not stronger than the source. Unsupported statements are removed; if
     none is left, or what is left does not answer the question, MediBot abstains.
     Retrieval scores alone can't do this: a passage listing "anemia" among the
     signs of coeliac disease scores 0.7 for "symptoms of anemia".
     A number is then checked without the LLM: it must be printed in a cited passage.
- **French and Arabic questions are also searched in English.** Most documents are
  in English or French, and the cross-encoder scores a question in one language
  against a passage in another far lower than the same pair in one language (0.017 vs
  0.995 for a French headache question). One short LLM call translates the question;
  both are searched and reranked, and each passage keeps its best score. The answer is
  still written in the user's language.
- **A passage keeps its context.** Each chunk carries the heading of its section, so
  "sweeten foods with sugar and jam" reads as advice from "Key recommendations for
  underweight individuals", not as general advice. The heading is embedded, reranked,
  and shown to both the LLM and the verifier.
- **The draft is never shown.** The API still streams the draft tokens (marked as
  such), but the UI shows progress steps and then only the verified answer, and it
  locks every input until the answer arrives.
- **Public documents first.** When two passages score about the same, the one from
  a document written for the public wins (`professional_weight: 0.9`); passages from
  professional documents are labelled as such for the LLM and in the UI.
- **Citations are numbers, not free text.** The model writes `[n]`, and the server
  maps `n` to the passage it supplied. A number outside the list is removed, so a
  citation can't point to a document that wasn't retrieved.
- **Fixed messages are hand-translated.** "No evidence", refusals and emergency
  texts are never generated, so they're always correct and in the right language.
- **Query rewriting only when there is history.** First questions go to retrieval
  unchanged, which saves one LLM call.
