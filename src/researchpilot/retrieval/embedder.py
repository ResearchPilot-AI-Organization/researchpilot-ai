"""Sentence-Transformers embedding wrapper.

Handles model-family query/document prefixes (BGE, E5, GTE...) so queries and
passages are embedded the way each model was trained, and always returns
L2-normalised float32 arrays so cosine similarity == dot product.
"""

from __future__ import annotations

import logging
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

log = logging.getLogger(__name__)

_BGE_QUERY = "Represent this sentence for searching relevant passages: "


def default_prefixes(model_name: str) -> tuple[str, str]:
    """(query_prefix, document_prefix) recommended for a model family."""
    name = model_name.lower()
    if "e5" in name and "instruct" not in name:
        return "query: ", "passage: "
    if "bge" in name and "m3" not in name and "en" in name:
        return _BGE_QUERY, ""
    if "nomic-embed" in name:
        return "search_query: ", "search_document: "
    return "", ""


@runtime_checkable
class Embedder(Protocol):
    model_name: str

    @property
    def dimension(self) -> int: ...
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...


def _pick_device(device: str | None) -> str:
    if device:
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        batch_size: int = 64,
        normalize: bool = True,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        max_seq_length: int | None = None,
    ):
        self.model_name = model_name
        self.device = _pick_device(device)
        self.batch_size = batch_size
        self.normalize = normalize
        q, d = default_prefixes(model_name)
        self.query_prefix = q if query_prefix is None else query_prefix
        self.document_prefix = d if document_prefix is None else document_prefix
        self.max_seq_length = max_seq_length
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("Loading embedding model %s on %s", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            if self.max_seq_length:
                self._model.max_seq_length = self.max_seq_length
        return self._model

    @property
    def dimension(self) -> int:
        getter = getattr(self.model, "get_sentence_embedding_dimension", None)
        return int(getter()) if getter else int(self.embed_query("probe").shape[-1])

    def _encode(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        vecs = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        return self._encode([self.document_prefix + t for t in texts], show_progress)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_queries([text])[0]


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder — for tests/CI only (no download).

    Select it with ``--model hashing:384``. Lexical, not semantic: never use its
    metrics as results.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.model_name = f"hashing:{dim}"

    @property
    def dimension(self) -> int:
        return self.dim

    def _vec(self, text: str) -> np.ndarray:
        import hashlib
        import re

        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_documents(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def build_embedder(cfg):
    if cfg.embedding_model.startswith("hashing:"):
        return HashingEmbedder(int(cfg.embedding_model.split(":", 1)[1]))
    return SentenceTransformerEmbedder(
        cfg.embedding_model,
        device=cfg.device,
        batch_size=cfg.embed_batch_size,
        normalize=cfg.normalize_embeddings,
        query_prefix=cfg.query_prefix,
        document_prefix=cfg.document_prefix,
        max_seq_length=cfg.max_seq_length,
    )
