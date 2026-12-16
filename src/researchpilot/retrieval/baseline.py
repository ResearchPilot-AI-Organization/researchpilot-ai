"""Traditional (single-pass) LangChain RAG baseline: experimental configuration A.

    query -> retrieve top-k -> number evidence [1]..[k] -> prompt -> LLM -> answer
          -> map [n] to paper / page / chunk_id, detect insufficient-evidence answers

No routing, query rewriting, retrieval grading, retries or verification: this
is what the LangGraph pipeline is compared against.

Owner: Member 3. It lives next to Member 2's retriever but only depends on the
``Retriever`` protocol below, which ``SemanticRetriever`` and ``GraphRetriever``
already satisfy.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from researchpilot.contracts import ResearchResponse
from researchpilot.intelligence.citations import resolve_citations, to_evidence
from researchpilot.intelligence.model_factory import model_name
from researchpilot.intelligence.prompts import (
    NO_EVIDENCE_ANSWER, QA_PROMPT, format_context, split_insufficient_evidence,
)

DEFAULT_TOP_K = 5
REFUSAL_ANSWER = "The model declined to answer this question."


@runtime_checkable
class Retriever(Protocol):
    """Anything with ``search(query, top_k) -> passages`` (ranked, best first)."""

    def search(self, query: str, top_k: int | None = None) -> Sequence[Any]: ...


def message_text(message: BaseMessage | str) -> str:
    """Text of a chat message, without thinking or tool blocks."""
    if isinstance(message, str):
        return message
    text = getattr(message, "text", None)
    if isinstance(text, str):  # check first: in langchain-core 1.x it is a callable str
        return str(text)
    if callable(text):  # older langchain-core exposed text() as a method
        text = text()
    return text if isinstance(text, str) else str(message.content)


def build_baseline_chain(retriever: Retriever, llm: BaseChatModel,
                         top_k: int = DEFAULT_TOP_K) -> Runnable[dict[str, Any], ResearchResponse]:
    """Input ``{"query": str, "top_k": int | None}``; output ``ResearchResponse``."""
    generate = QA_PROMPT | llm
    name = model_name(llm)

    def retrieve(inputs: dict[str, Any]) -> list[Any]:
        query = str(inputs.get("query") or "").strip()
        if not query:
            raise ValueError("query must be a non-empty string")
        return to_evidence(retriever.search(query, top_k=int(inputs.get("top_k") or top_k)))

    def answer(inputs: dict[str, Any]) -> BaseMessage | None:
        if not inputs["evidence"]:
            return None  # nothing to ground on: skip the LLM call
        return generate.invoke({"question": inputs["query"], "context": format_context(inputs["evidence"])})

    def finalize(inputs: dict[str, Any]) -> ResearchResponse:
        evidence, message = inputs["evidence"], inputs["message"]
        common = {"query": inputs["query"], "evidence": evidence, "model": name}
        if message is None:
            return ResearchResponse(**common, answer=NO_EVIDENCE_ANSWER,
                                    insufficient_evidence=True, stop_reason="no_evidence")
        metadata = getattr(message, "response_metadata", None) or {}
        stop_reason = metadata.get("stop_reason") or metadata.get("finish_reason")
        if stop_reason == "refusal":
            return ResearchResponse(**common, answer=REFUSAL_ANSWER, stop_reason=stop_reason)
        insufficient, text = split_insufficient_evidence(message_text(message))
        citations, invalid = resolve_citations(text, evidence)
        return ResearchResponse(**common, answer=text, citations=citations,
                                invalid_citation_markers=invalid,
                                insufficient_evidence=insufficient, stop_reason=stop_reason)

    return (
        RunnablePassthrough.assign(evidence=RunnableLambda(retrieve))
        | RunnablePassthrough.assign(message=RunnableLambda(answer))
        | RunnableLambda(finalize)
    ).with_config(run_name="traditional_rag_baseline")


def answer_query(query: str, retriever: Retriever, llm: BaseChatModel,
                 top_k: int = DEFAULT_TOP_K) -> ResearchResponse:
    """Answer one query with the traditional RAG baseline."""
    return build_baseline_chain(retriever, llm, top_k).invoke({"query": query, "top_k": top_k})
