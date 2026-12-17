"""Shared data contracts (shared ownership; review changes with the whole team).

Generation-side schemas, proposed by Member 3:

* ``EvidenceChunk``     a retrieved passage as shown to the generator, numbered [marker]
* ``Citation``          one [marker] in an answer, resolved to paper / page / chunk_id
* ``ResearchResponse``  the generator's output; the traditional baseline and the
                        LangGraph pipeline both return it, so they can be evaluated the same way

Retrieval-side types (``Chunk``, ``RetrievedPassage``) are defined by Member 2 in
``researchpilot.retrieval.schema``. ``intelligence.citations.to_evidence`` converts them.
"""

from __future__ import annotations

from typing import Literal
from .retrieval.graph import RetrievalState

from pydantic import BaseModel, Field, computed_field


def format_pages(page_start: int | None, page_end: int | None) -> str:
    if page_start is None:
        return ""
    if page_end is None or page_end == page_start:
        return f"p. {page_start}"
    return f"pp. {page_start}-{page_end}"


class EvidenceChunk(BaseModel):
    """A retrieved passage, numbered as it appears in the generation prompt."""

    marker: int = Field(ge=1, description="1-based position in the prompt context: cited as [marker]")
    chunk_id: str
    paper_id: str
    title: str
    text: str
    page_start: int | None = None
    page_end: int | None = None
    source_url: str | None = None
    domain: str | None = None
    score: float | None = Field(default=None, description="retrieval similarity (higher is better)")

    @computed_field
    @property
    def pages(self) -> str:
        return format_pages(self.page_start, self.page_end)


class Citation(BaseModel):
    """A [marker] in an answer, resolved to the evidence it points at."""

    marker: int = Field(ge=1)
    chunk_id: str
    paper_id: str
    title: str
    page_start: int | None = None
    page_end: int | None = None
    source_url: str | None = None
    score: float | None = None

    @classmethod
    def from_evidence(cls, evidence: EvidenceChunk) -> "Citation":
        return cls(**evidence.model_dump(include={
            "marker", "chunk_id", "paper_id", "title", "page_start", "page_end", "source_url", "score",
        }))

    @computed_field
    @property
    def pages(self) -> str:
        return format_pages(self.page_start, self.page_end)

    @computed_field
    @property
    def reference(self) -> str:
        """``[1] Title (paper_id), p. 3, chunk 2411.18583v1_p3_c2``."""
        parts = [f"[{self.marker}] {self.title} ({self.paper_id})"]
        if self.pages:
            parts.append(self.pages)
        parts.append(f"chunk {self.chunk_id}")
        return ", ".join(parts)


class ResearchResponse(BaseModel):
    """An answer with its citations and the evidence it was generated from."""

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[EvidenceChunk] = Field(default_factory=list)
    invalid_citation_markers: list[int] = Field(
        default_factory=list, description="cited numbers with no matching evidence (hallucinated citations)")
    insufficient_evidence: bool = Field(
        default=False, description="the generator declined because the evidence does not answer the query")
    pipeline: str = "traditional_rag"
    model: str | None = None
    stop_reason: str | None = None

    @computed_field
    @property
    def grounded(self) -> bool:
        """At least one valid citation, and not an insufficient-evidence answer."""
        return bool(self.citations) and not self.insufficient_evidence

    def references(self) -> str:
        return "\n".join(c.reference for c in self.citations)


# Shared agentic workflow state

Route = Literal["research", "general", "ambiguous", "out_of_scope"]


class ResearchState(RetrievalState, total=False):
    route: Route
    clarification_question: str
    answer: str
