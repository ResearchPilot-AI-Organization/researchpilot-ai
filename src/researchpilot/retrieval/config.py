"""Configuration for the ResearchPilot retrieval layer.

Precedence (lowest to highest):
  1. defaults in this file
  2. configs/retrieval.json   (the *finalized* config written by `experiment`; path via RP_CONFIG)
  3. RP_* environment variables
  4. explicit overrides (CLI flags / keyword arguments)
"""

from __future__ import annotations

import importlib
import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

CANONICAL_DOMAINS: tuple[str, ...] = ("LLM", "RAG", "Agentic AI")
DEFAULT_CONFIG_FILE = Path("configs/retrieval.json")

# env var -> (field, type)
_ENV_VARS: dict[str, tuple[str, type]] = {
    "RP_CHUNKS_PATH": ("chunks_path", str),
    "RP_EMBEDDING_MODEL": ("embedding_model", str),
    "RP_DEVICE": ("device", str),
    "RP_EMBED_BATCH_SIZE": ("embed_batch_size", int),
    "RP_EMBED_WITH_TITLE": ("embed_with_title", bool),
    "RP_CHROMA_DIR": ("persist_dir", str),
    "RP_COLLECTION": ("collection_name", str),
    "RP_TOP_K": ("default_top_k", int),
    "RP_STRICT": ("strict", bool),
    "RP_MAX_RETRIES": ("max_retries", int),
    "RP_SUFFICIENT_SCORE": ("sufficient_score", float),
    "RP_PARTIAL_SCORE": ("partial_score", float),
    "RP_MIN_TERM_COVERAGE": ("min_term_coverage", float),
    "RP_INSUFFICIENT_POLICY": ("insufficient_policy", str),
    "RP_RETRY_ON_PARTIAL": ("retry_on_partial", bool),
    "RP_QUERY_TRANSFORMER": ("query_transformer", str),
    "RP_GENERATOR": ("generator", str),
}


def _cast(value: Any, typ: type) -> Any:
    if typ is bool and isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return typ(value)


@dataclass
class RetrievalConfig:
    # --- data -------------------------------------------------------------
    chunks_path: Path = Path("data/processed/retrieval_chunks.json")
    # Optional explicit mapping {canonical_field: field_name_in_dataset}.
    field_map: dict[str, str] = field(default_factory=dict)

    # --- expected corpus shape (validation) -------------------------------
    expected_chunks: int | None = 15_495
    expected_papers: int | None = 162
    expected_domains: tuple[str, ...] = CANONICAL_DOMAINS
    strict: bool = True
    require_pages: bool = True

    # --- embeddings -------------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    device: str | None = None
    embed_batch_size: int = 64
    normalize_embeddings: bool = True
    embed_with_title: bool = True
    max_seq_length: int | None = None
    query_prefix: str | None = None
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
    min_term_coverage: float = 0.5
    retry_on_partial: bool = False     # False: rewrite/retry only when evidence is insufficient
    # What to do when evidence is still insufficient after the last retry:
    #   "abstain"  -> skip generation, return a standard "not enough evidence" answer + best passages
    #   "generate" -> call the generator anyway, with insufficient_evidence=True so it can hedge
    insufficient_policy: str = "abstain"

    # --- integration hooks ("package.module:function") ---------------------
    query_transformer: str | None = None   # Member 1: transform_query(question, previous_query, feedback) -> str
    generator: str | None = None           # Member 3: generate(question, evidence, evidence_context, insufficient_evidence) -> dict

    # ----------------------------------------------------------------- loading
    def apply(self, values: dict[str, Any]) -> "RetrievalConfig":
        names = {f.name for f in fields(self)}
        for key, value in values.items():
            if key.startswith("_") or value is None:
                continue
            if key not in names:
                raise AttributeError(f"Unknown RetrievalConfig field: {key}")
            if key in {"chunks_path", "persist_dir"}:
                value = Path(str(value).replace("\\", "/"))   # portable: files saved on Windows load on Linux/Mac
            elif key == "expected_domains":
                value = tuple(value)
            setattr(self, key, value)
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> "RetrievalConfig":
        return cls().apply(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_env(cls, config_file: str | Path | None = None, **overrides: Any) -> "RetrievalConfig":
        cfg = cls()
        path = Path(config_file or os.getenv("RP_CONFIG") or DEFAULT_CONFIG_FILE)
        if path.exists():
            cfg.apply(json.loads(path.read_text(encoding="utf-8")))
            cfg._source_file = str(path)  # type: ignore[attr-defined]
        for var, (name, typ) in _ENV_VARS.items():
            raw = os.getenv(var)
            if raw not in (None, ""):
                cfg.apply({name: _cast(raw, typ)})
        return cfg.apply(overrides)

    def save(self, path: str | Path = DEFAULT_CONFIG_FILE, keys: list[str] | None = None, **meta: Any) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if keys:
            data = {k: data[k] for k in keys}
        data.update({f"_{k}": v for k, v in meta.items()})
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["chunks_path"] = self.chunks_path.as_posix()   # always "/" so configs work on every OS
        d["persist_dir"] = self.persist_dir.as_posix()
        d["expected_domains"] = list(self.expected_domains)
        return d


def load_callable(spec: str | Callable | None) -> Callable | None:
    """Resolve "package.module:function" (or pass a callable through)."""
    if spec is None or callable(spec):
        return spec
    module_name, _, attr = str(spec).partition(":")
    if not module_name or not attr:
        raise ValueError(f"Expected 'package.module:function', got {spec!r}")
    obj = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{spec} is not callable")
    return obj
