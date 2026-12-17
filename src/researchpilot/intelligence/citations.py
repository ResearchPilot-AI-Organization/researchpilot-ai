"""Evidence numbering and passage-based citations.

``to_evidence`` turns retrieval results into numbered ``EvidenceChunk``s.
``resolve_citations`` maps the [n] markers in an answer back to them.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from researchpilot.contracts import Citation, EvidenceChunk

# [1]  [1, 3]  [1;3]  [2-4]  [2–4]
_MARKER_RE = re.compile(r"\[(\s*\d+\s*(?:[-–,;]\s*\d+\s*)*)\]")
_MAX_RANGE = 50  # guards against "[1-2024]"-style text being read as a huge range


# --------------------------------------------------------------------------- evidence
def _field(passage: Any, name: str) -> Any:
    """Read a field from a passage object or dict, then from its ``metadata``."""
    if isinstance(passage, Mapping):
        value, meta = passage.get(name), passage.get("metadata") or {}
    else:
        value, meta = getattr(passage, name, None), getattr(passage, "metadata", None) or {}
    return meta.get(name) if value is None or value == "" else value


def _to_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def to_evidence(passages: Sequence[Any]) -> list[EvidenceChunk]:
    """Number retrieval results [1]..[k], keeping their source metadata.

    Accepts Member 2's ``RetrievedPassage`` objects (``page_start``/``page_end``,
    ``metadata.source_url``), their ``to_dict()`` form, and ingestion-style
    ``{"page_content", "metadata": {"page", ...}}`` records.
    """
    evidence = []
    for marker, p in enumerate(passages, 1):
        start = _to_int(_field(p, "page_start"))
        if start is None:
            start = _to_int(_field(p, "page"))
        end = _to_int(_field(p, "page_end"))
        score = _field(p, "score")
        evidence.append(EvidenceChunk(
            marker=marker,
            chunk_id=str(_field(p, "chunk_id") or ""),
            paper_id=str(_field(p, "paper_id") or ""),
            title=str(_field(p, "title") or ""),
            text=str(_field(p, "text") or _field(p, "page_content") or ""),
            page_start=start,
            page_end=end if end is not None else start,
            source_url=_field(p, "source_url") or _field(p, "pdf_url"),
            domain=_field(p, "domain") or _field(p, "topic"),
            score=float(score) if score is not None else None,
        ))
    return evidence


# --------------------------------------------------------------------------- citations
def extract_markers(answer: str) -> list[int]:
    """Return the cited numbers in order of first appearance, without duplicates."""
    seen: dict[int, None] = {}
    for match in _MARKER_RE.finditer(answer):
        for part in re.split(r"[,;]", match.group(1)):
            bounds = [int(n) for n in re.split(r"[-–]", part) if n.strip()]
            if len(bounds) == 2 and 0 <= bounds[1] - bounds[0] <= _MAX_RANGE:
                numbers = range(bounds[0], bounds[1] + 1)
            else:
                numbers = bounds
            for n in numbers:
                seen.setdefault(n, None)
    return list(seen)


def resolve_citations(answer: str, evidence: Sequence[EvidenceChunk]) -> tuple[list[Citation], list[int]]:
    """Map markers to evidence. Returns ``(citations, invalid_markers)``.

    Numbers with no matching evidence are returned as invalid and never
    mapped, so a hallucinated "[7]" cannot point at a real chunk.
    """
    by_marker = {e.marker: e for e in evidence}
    citations: list[Citation] = []
    invalid: list[int] = []
    for n in extract_markers(answer):
        if n in by_marker:
            citations.append(Citation.from_evidence(by_marker[n]))
        else:
            invalid.append(n)
    return citations, invalid
