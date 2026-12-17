"""Prompts for evidence-grounded scientific question answering.

Evidence is numbered [1]..[k] in retrieval order. The model cites those
numbers, and ``citations.py`` maps them back to paper, page and chunk_id.
When the evidence does not answer the question, the model starts its reply
with ``INSUFFICIENT_EVIDENCE_TAG`` so abstentions can be detected and evaluated.
"""

from __future__ import annotations

from typing import Sequence

from langchain_core.prompts import ChatPromptTemplate

from researchpilot.contracts import EvidenceChunk

INSUFFICIENT_EVIDENCE_TAG = "INSUFFICIENT_EVIDENCE:"

SYSTEM_PROMPT = f"""You are ResearchPilot, a research assistant that answers questions about \
scientific papers on large language models, retrieval-augmented generation and agentic AI.

Answer the question using only the numbered passages provided. They are excerpts \
retrieved from the paper collection, and they are your only source of evidence.

Citations:
- Put the passage number in square brackets after each claim it supports, e.g. "... [2]".
- Cite several passages as separate brackets, e.g. "[1][3]".
- Only cite numbers that appear in the passage list. Never cite a paper that is not \
in the list, even if you know it.

If the passages do not contain enough information to answer, start your reply with \
"{INSUFFICIENT_EVIDENCE_TAG}" and then briefly say what the passages do cover, with \
citations. Do not fill gaps from your own knowledge.

Write a concise answer of one to three short paragraphs, in plain prose."""

HUMAN_PROMPT = """Passages:

{context}

Question: {question}"""

QA_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])

NO_EVIDENCE_ANSWER = (
    "I could not find any passages in the paper collection that relate to this "
    "question, so I cannot answer it from the corpus."
)


def format_evidence(evidence: EvidenceChunk) -> str:
    source = ", ".join(x for x in (evidence.paper_id, evidence.pages, f"chunk {evidence.chunk_id}") if x)
    return f"[{evidence.marker}] {evidence.title or 'Untitled'} ({source})\n{' '.join(evidence.text.split())}"


def format_context(evidence: Sequence[EvidenceChunk]) -> str:
    """Render evidence as the numbered passage list used in the prompt."""
    return "\n\n".join(format_evidence(e) for e in evidence)


def split_insufficient_evidence(answer: str) -> tuple[bool, str]:
    """Return ``(insufficient, answer_without_tag)``."""
    stripped = answer.strip()
    if stripped.upper().startswith(INSUFFICIENT_EVIDENCE_TAG):
        return True, stripped[len(INSUFFICIENT_EVIDENCE_TAG):].strip()
    return False, stripped
