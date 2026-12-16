"""Configuration for the ResearchPilot retrieval layer.

Every value can be overridden with an environment variable (``RP_*``) or a CLI
flag, so the same code runs locally, in CI and inside the LangGraph app.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CANONICAL_DOMAINS: tuple[str, ...] = ("LLM", "RAG", "Agentic AI")


def _env(name: str, default: Any, cast=str) -> Any:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    if cast is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return cast(raw)


@dataclass
class RetrievalConfig:
    # --- data -------------------------------------------------------------
    chunks_path: Path = Path("data/processed/retrieval_chunks.json")
    # Optional explicit mapping {canonical_field: field_name_in_dataset}.
    # Canonical fields: chunk_id, paper_id, title, text, page_start, page_end, domain.
    field_map: dict[str, str] = field(default_factory=dict)

    # --- expected corpus shape (validation) -------------------------------
    expected_chunks: int | None = 15_495
    expected_papers: int | None = 162
    expected_domains: tuple[str, ...] = CANONICAL_DOMAINS
    strict: bool = True          # count/domain mismatches are errors, not warnings
    require_pages: bool = True   # every chunk must carry page metadata

    # --- embeddings -------------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    device: str | None = None    # None = auto (cuda > mps > cpu)
    embed_batch_size: int = 64
    normalize_embeddings: bool = True
    embed_with_title: bool = True   # embed "title\n\ntext" (stored document stays raw text)
    max_seq_length: int | None = None
    query_prefix: str | None = None     # None = auto-detect from model family
    document_prefix: str | None = None

    # --- vector store -----------------------------------------------------
    persist_dir: Path = Path("data/vector_store/chroma")
    collection_name: str = "researchpilot_chunks"
    upsert_batch_size: int = 1_000

    # --- search -----------------------------------------------------------
    default_top_k: int = 5
    max_top_k: int = 100

    # --- LangGraph retrieval feedback / retry loop -------------------------
    max_retries: int = 2               # at most 1 + max_retries retrieval attempts
    sufficient_score: float = 0.70     # top-1 cosine for "sufficient" (calibrate per model)
    partial_score: float = 0.55
    min_term_coverage: float = 0.5     # share of question keywords found in the top passages

    @classmethod
    def from_env(cls, **overrides: Any) -> "RetrievalConfig":
        cfg = cls(
            chunks_path=Path(_env("RP_CHUNKS_PATH", str(cls.chunks_path))),
            embedding_model=_env("RP_EMBEDDING_MODEL", cls.embedding_model),
            device=_env("RP_DEVICE", None),
            embed_batch_size=_env("RP_EMBED_BATCH_SIZE", cls.embed_batch_size, int),
            persist_dir=Path(_env("RP_CHROMA_DIR", str(cls.persist_dir))),
            collection_name=_env("RP_COLLECTION", cls.collection_name),
            default_top_k=_env("RP_TOP_K", cls.default_top_k, int),
            strict=_env("RP_STRICT", cls.strict, bool),
            max_retries=_env("RP_MAX_RETRIES", cls.max_retries, int),
            sufficient_score=_env("RP_SUFFICIENT_SCORE", cls.sufficient_score, float),
            partial_score=_env("RP_PARTIAL_SCORE", cls.partial_score, float),
        )
        for key, value in overrides.items():
            if value is None:
                continue
            if not hasattr(cfg, key):
                raise AttributeError(f"Unknown RetrievalConfig field: {key}")
            if key in {"chunks_path", "persist_dir"}:
                value = Path(value)
            setattr(cfg, key, value)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["chunks_path"] = str(self.chunks_path)
        d["persist_dir"] = str(self.persist_dir)
        d["expected_domains"] = list(self.expected_domains)
        return d
