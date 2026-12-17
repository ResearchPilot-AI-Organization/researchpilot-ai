"""Bridge: agentic retrieval workflow (Member 2) -> generation layer (Member 3).

The LangGraph loop decides *which* passages are the evidence (assessment, conditional
rewriting, bounded retries, fusion). The answer is then produced by Member 3's own
generation chain (``retrieval.baseline.build_baseline_chain``: numbered evidence, QA prompt,
citation resolution, INSUFFICIENT_EVIDENCE detection) fed with exactly those passages.

So the agentic pipeline and the traditional baseline share prompt, model and citation
logic, and both return a ``ResearchResponse``. The only difference between them is retrieval,
which is what the A/B comparison should isolate.

    from researchpilot.retrieval.generation import answer_query_agentic
    response = answer_query_agentic("How does Self-RAG decide when to retrieve?", retriever, llm)

Plug-in form for the graph (``RP_GENERATOR``):
    RP_GENERATOR=researchpilot.retrieval.generation:generate     # model from RP_LLM_PROVIDER / RP_LLM_MODEL
"""

from __future__ import annotations

import time
from typing import Any, Sequence

from researchpilot.contracts import ResearchResponse
from researchpilot.intelligence.citations import to_evidence
from researchpilot.intelligence.model_factory import build_chat_model, model_name

from .baseline import build_baseline_chain
from .config import RetrievalConfig
from .graph import INSUFFICIENT_EVIDENCE_ANSWER, build_agentic_pipeline, initial_state, summarize_timings

PIPELINE_NAME = "agentic_rag"


class _FixedEvidence:
    """Retriever stand-in that returns the passages the agentic loop already selected."""

    def __init__(self, passages: Sequence[dict]):
        self.passages = list(passages)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        return self.passages if top_k is None else self.passages[:top_k]


def make_llm_generator(llm):
    """Generator for the graph's ``generate`` node, backed by Member 3's generation chain."""
    name = model_name(llm)

    def generate(question: str, evidence: Sequence[dict], evidence_context: str = "",
                 insufficient_evidence: bool = False) -> dict[str, Any]:
        chain = build_baseline_chain(_FixedEvidence(evidence), llm, top_k=max(len(evidence), 1))
        response = chain.invoke({"query": question, "top_k": max(len(evidence), 1)})
        response = response.model_copy(update={"pipeline": PIPELINE_NAME, "model": name})
        return {"answer": response.answer, "response": response.model_dump(mode="json"),
                "retrieval_insufficient": insufficient_evidence}

    generate.model_name = name  # type: ignore[attr-defined]
    return generate


_DEFAULT_GENERATOR = None


def generate(question: str, evidence: Sequence[dict], evidence_context: str = "",
             insufficient_evidence: bool = False) -> dict[str, Any]:
    """Default generator for ``RP_GENERATOR``: chat model built once from RP_LLM_PROVIDER / RP_LLM_MODEL."""
    global _DEFAULT_GENERATOR
    if _DEFAULT_GENERATOR is None:
        _DEFAULT_GENERATOR = make_llm_generator(build_chat_model())
    return _DEFAULT_GENERATOR(question=question, evidence=evidence, evidence_context=evidence_context,
                              insufficient_evidence=insufficient_evidence)


def response_from_state(state: dict[str, Any], model: str | None = None) -> ResearchResponse:
    """Turn a finished agentic run into the shared ``ResearchResponse`` contract."""
    generation = state.get("generation") or {}
    if "response" in generation:
        return ResearchResponse.model_validate(generation["response"])
    passages = state.get("retrieved_passages", [])
    if generation.get("abstained"):
        return ResearchResponse(query=state["question"], answer=INSUFFICIENT_EVIDENCE_ANSWER,
                                evidence=to_evidence(passages), insufficient_evidence=True,
                                pipeline=PIPELINE_NAME, model=model, stop_reason="insufficient_retrieval")
    if "error" in generation:
        raise RuntimeError(f"generator failed: {generation['error']}")
    return ResearchResponse(query=state["question"], answer=state.get("answer", ""),
                            evidence=to_evidence(passages), pipeline=PIPELINE_NAME, model=model,
                            stop_reason="no_generator")


def agentic_trace(state: dict[str, Any]) -> dict[str, Any]:
    """Retrieval-side facts about a run, for evaluation next to the ResearchResponse."""
    return {
        "retries": state.get("retry_count", 0),
        "query_history": state.get("query_history", []),
        "grade_history": state.get("grade_history", []),
        "evidence_status": state.get("evidence_status"),
        "retrieval_insufficient": state.get("insufficient_evidence"),
        "retrieval_feedback": state.get("retrieval_feedback"),
        "timings_ms": summarize_timings(state),
        "errors": state.get("errors", []),
    }


def build_agentic_rag(retriever, llm, cfg: RetrievalConfig | None = None, transformer=None,
                      insufficient_policy: str | None = None):
    """Compiled agentic RAG graph whose generate node uses Member 3's generation chain."""
    return build_agentic_pipeline(retriever, cfg or RetrievalConfig(), transformer=transformer,
                                  generator=make_llm_generator(llm), insufficient_policy=insufficient_policy)


def answer_query_agentic(query: str, retriever, llm, cfg: RetrievalConfig | None = None, top_k: int | None = None,
                         graph=None, with_trace: bool = False):
    """Agentic counterpart of ``retrieval.baseline.answer_query``: returns a ``ResearchResponse``
    (and the agentic trace if ``with_trace``)."""
    graph = graph or build_agentic_rag(retriever, llm, cfg)
    t0 = time.perf_counter()
    state = graph.invoke(initial_state(query, top_k=top_k))
    response = response_from_state(state, model=model_name(llm))
    if not with_trace:
        return response
    trace = agentic_trace(state)
    trace["latency_s"] = round(time.perf_counter() - t0, 3)
    return response, trace
