"""Canonical chunk / result types shared by the retrieval layer."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import CANONICAL_DOMAINS

# Accepted source field names for each canonical field (first match wins).
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "chunk_id": ("chunk_id", "id", "chunk_uid", "uid", "chunkId"),
    "paper_id": ("paper_id", "doc_id", "document_id", "arxiv_id", "source_id", "paperId"),
    "title": ("title", "paper_title", "doc_title", "document_title"),
    "text": ("text", "chunk_text", "content", "page_content", "passage", "chunk"),
    "page_start": ("page_start", "start_page", "page", "page_number", "page_num", "pageNumber"),
    "page_end": ("page_end", "end_page"),
    "domain": ("domain", "category", "topic", "field"),
}
CANONICAL_FIELDS = tuple(FIELD_ALIASES)


def _norm_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


_DOMAIN_LOOKUP = {_norm_key(d): d for d in CANONICAL_DOMAINS}
_DOMAIN_LOOKUP.update({
    "llms": "LLM", "largelanguagemodel": "LLM", "largelanguagemodels": "LLM",
    "retrievalaugmentedgeneration": "RAG",
    "agentic": "Agentic AI", "agents": "Agentic AI", "aiagents": "Agentic AI",
    "agent": "Agentic AI", "llmagents": "Agentic AI",
})


def canonical_domain(value: Any) -> str | None:
    """Map spelling variants ("agentic_ai", "rag", "LLMs") to canonical names.

    Unknown values are returned stripped but otherwise unchanged so validation
    can report them.
    """
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    return _DOMAIN_LOOKUP.get(_norm_key(raw), raw)


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    title: str
    text: str
    page_start: int | None
    page_end: int | None
    domain: str | None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def pages(self) -> str:
        return format_pages(self.page_start, self.page_end)

    def to_metadata(self) -> dict[str, str | int | float | bool]:
        """Flatten to Chroma-compatible metadata (scalars only, no None)."""
        meta: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "paper_id": self.paper_id,
            "title": self.title,
            "domain": self.domain or "",
            "pages": self.pages,
        }
        if self.page_start is not None:
            meta["page_start"] = int(self.page_start)
        if self.page_end is not None:
            meta["page_end"] = int(self.page_end)
        for key, value in self.extra.items():
            if key in meta or value is None:
                continue
            if hasattr(value, "item") and not isinstance(value, (str, bytes)):
                try:  # numpy scalar -> python scalar (parquet/csv sources)
                    value = value.item()
                except (ValueError, AttributeError):
                    value = value.tolist() if hasattr(value, "tolist") else str(value)
            if isinstance(value, (str, int, float, bool)):
                meta[key] = value
            elif isinstance(value, (list, tuple)):
                meta[key] = "; ".join(str(v) for v in value)
            else:
                meta[key] = str(value)
        return meta


def format_pages(page_start: int | None, page_end: int | None) -> str:
    if page_start is None and page_end is None:
        return ""
    if page_end is None or page_end == page_start:
        return str(page_start)
    if page_start is None:
        return str(page_end)
    return f"{page_start}-{page_end}"


@dataclass
class RetrievedPassage:
    rank: int
    chunk_id: str
    paper_id: str
    title: str
    text: str
    page_start: int | None
    page_end: int | None
    domain: str | None
    score: float          # cosine similarity (higher is better)
    distance: float       # raw Chroma cosine distance (= 1 - score)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def pages(self) -> str:
        return format_pages(self.page_start, self.page_end)

    def citation(self) -> str:
        pages = self.pages
        page_part = f", p. {pages}" if pages and "-" not in pages else (f", pp. {pages}" if pages else "")
        return f"{self.title} [{self.paper_id}]{page_part}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pages"] = self.pages
        d["citation"] = self.citation()
        return d
