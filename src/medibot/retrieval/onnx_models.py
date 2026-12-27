"""bge-m3 and bge-reranker-v2-m3 through ONNX Runtime, without PyTorch.

Used by the public deployment (Streamlit Community Cloud: CPU only, ~2.7 GB of
memory). The 8-bit ONNX exports are about a quarter of the size of the original
models (~570 MB each) and need only `onnxruntime` and `tokenizers`, so the two
models fit in memory together.

Same models as the local setup: the dense vector of bge-m3 is its normalised
[CLS] embedding, and the reranker score is the sigmoid of its single logit.
"""

from __future__ import annotations

import math
import os

import numpy as np


def _session(repo: str, filename: str):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    threads = int(os.environ.get("MEDIBOT_ONNX_THREADS", "0"))  # 0 = let ONNX Runtime decide
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def _tokenizer(repo: str, max_length: int):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
    tok.enable_truncation(max_length)
    tok.enable_padding(pad_id=tok.token_to_id("<pad>") or 1, pad_token="<pad>")
    return tok


def _feeds(session, encodings) -> dict[str, np.ndarray]:
    ids = np.array([e.ids for e in encodings], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
    names = {i.name for i in session.get_inputs()}
    feeds = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in names:
        feeds["token_type_ids"] = np.zeros_like(ids)
    return feeds


class OnnxEmbedder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model_name = cfg.model  # the model the vectors belong to (BAAI/bge-m3), checked against the index
        self.session = _session(cfg.onnx_repo, cfg.onnx_file)
        self.tokenizer = _tokenizer(cfg.onnx_repo, 512)

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        out = []
        for start in range(0, len(texts), self.cfg.batch_size):
            batch = self.tokenizer.encode_batch([prefix + t for t in texts[start:start + self.cfg.batch_size]])
            hidden = self.session.run(None, _feeds(self.session, batch))[0]
            cls = hidden[:, 0, :] if hidden.ndim == 3 else hidden
            out.append(cls / np.linalg.norm(cls, axis=1, keepdims=True))
        return np.vstack(out).astype("float32")

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.cfg.query_prefix)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.cfg.passage_prefix)


class OnnxReranker:
    def __init__(self, cfg, batch_size: int = 8):
        self.model_name = cfg.model
        self.batch_size = batch_size
        self.session = _session(cfg.onnx_repo, cfg.onnx_file)
        self.tokenizer = _tokenizer(cfg.onnx_repo, cfg.max_length)

    def score(self, query: str, passages: list[str]) -> list[float]:
        # Batch passages of similar length: a batch is padded to its longest pair, and on a
        # small CPU the padding costs as much as real text. Scores come back in input order.
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        scores = [0.0] * len(passages)
        for start in range(0, len(order), self.batch_size):
            rows = order[start:start + self.batch_size]
            pairs = [(query, passages[i]) for i in rows]
            logits = self.session.run(None, _feeds(self.session, self.tokenizer.encode_batch(pairs)))[0]
            for i, x in zip(rows, np.asarray(logits).reshape(-1), strict=True):
                scores[i] = 1 / (1 + math.exp(-float(x)))
        return scores
