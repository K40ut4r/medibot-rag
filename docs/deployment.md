# Public deployment (Streamlit Community Cloud)

Live at **https://medibot-rag-k.streamlit.app/** (deployed from `main`).

The local setup (FastAPI + Streamlit, models on the GPU, Ollama) cannot run on Streamlit
Community Cloud: an app there gets **no GPU, at most ~2.7 GB of memory and up to 2 shared CPU
cores**, and only one process. The public demo therefore runs a variant of the same pipeline:

| | Local (`configs/settings.yaml`) | Public demo (`configs/cloud.yaml`) |
|---|---|---|
| Process | FastAPI service + Streamlit | Streamlit only; the pipeline runs in-process (`frontend/backend.py`) |
| Embeddings | `BAAI/bge-m3`, sentence-transformers | same model, 8-bit ONNX export `Xenova/bge-m3` |
| Reranker | `BAAI/bge-reranker-v2-m3` | same model, 8-bit ONNX export `onnx-community/bge-reranker-v2-m3-ONNX` |
| Language model | `qwen3.5:4b` through Ollama | Google Gemini API (free plan): `gemini-3.5-flash-lite`, falling back to `gemini-3.5-flash`, then `gemini-3.1-flash-lite` when a model hits its limit |
| Conversations | SQLite file on the computer | in memory, per browser session: visitors never see each other's history |
| Dependencies | `pyproject.toml` (PyTorch) | `requirements.txt` (ONNX Runtime, no PyTorch) |

Everything else (cleaning, chunking, retrieval rules, prompts, verification, safety) is the
same code with the same settings.

## The documents are not in the repository

The source PDFs and their text are not redistributed (most have no licence that allows it;
see `docs/data_card.md`). The repository holds only `deploy/vectors/`: the passage vectors
and, for each, its id and a hash of its text, plus the SHA-256 of every PDF. On its first
start the app downloads each PDF from its official address, checks it is the same file,
rebuilds the passages with the same code (PyMuPDF is pinned), and pairs each passage with its
vector by id and text hash. A passage whose text differs is dropped, never paired with the
wrong vector. This takes about two minutes, once per server start
(`src/medibot/deploy.py`).

After changing the documents or the ingestion code:

```bash
python scripts/build_index.py
python scripts/export_vectors.py   # rewrites deploy/vectors/, then commit it
```

## Deploying

1. Sign in to aistudio.google.com with a Google account and create an API key (**Get API key**).
2. On share.streamlit.io: **Create app**, repository `K40ut4r/medibot-rag`, branch `main`,
   main file `frontend/streamlit_app.py`. In **Advanced settings** choose Python 3.12 and paste
   the secrets:

   ```toml
   MEDIBOT_MODE = "embedded"
   GEMINI_API_KEY = "..."
   ```

3. Deploy. The first visit shows "Preparing MediBot" while the documents and the two models
   (~1.1 GB) are downloaded.

Optional secrets: `MEDIBOT_SESSION_LIMIT` (questions per visit, default 40; 0 = no limit).

## Privacy on the public demo

To write an answer, the question and the selected passages are sent to the Gemini API. On the free plan Google may use them to improve its services and have them read by human reviewers (Gemini API Additional Terms), and its terms say the API must not be used to provide medical advice: MediBot gives general information from public-health documents, with a disclaimer, and refers people to professionals. The Settings
page says so in the three languages. Nothing is stored on disk; a visitor's conversations
disappear when the browser session ends.

## Measured differences

See §5d "Public demo" in `docs/evaluation.md`.
