# MediBot image: one image, two services (api / ui) chosen by the compose command.
# Ollama runs on the host (it needs the GPU); the API reaches it via host.docker.internal.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface

WORKDIR /app

# CPU-only PyTorch keeps the image ~2 GB smaller; embeddings and reranking run fine on CPU.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.3,<3"

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY configs ./configs
COPY frontend ./frontend
COPY scripts ./scripts
COPY data/sources.yaml ./data/sources.yaml
COPY data/evaluation ./data/evaluation

RUN useradd --create-home medibot && mkdir -p /models /app/artifacts /app/data/raw /app/data/processed \
    && chown -R medibot /app /models
USER medibot

EXPOSE 8000 8501
CMD ["uvicorn", "medibot.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
