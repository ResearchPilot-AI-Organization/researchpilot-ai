"""Verified agentic RAG: retrieval, generation and self-correction."""

import time

from researchpilot.retrieval.generation import (
    answer_query_agentic,
    build_agentic_rag,
)
from researchpilot.graph.answer_verification import (
    build_answer_verification_graph,
)
from researchpilot.retrieval.config import RetrievalConfig


def answer_query_verified(
    query,
    retriever,
    llm,
    cfg=None,
    top_k=5,
    retrieval_graph=None,
    verification_graph=None,
):

    cfg = cfg or RetrievalConfig.from_env()

    if retrieval_graph is None:
        retrieval_graph = build_agentic_rag(
            retriever, llm, cfg
        )

    if verification_graph is None:
        verification_graph = build_answer_verification_graph(
            llm, max_revisions=2
        )

    started = time.perf_counter()

    initial_response, retrieval_trace = answer_query_agentic(
        query=query,
        retriever=retriever,
        llm=llm,
        cfg=cfg,
        top_k=top_k,
        graph=retrieval_graph,
        with_trace=True,
    )

    verification_started = time.perf_counter()

    state = verification_graph.invoke({
        "response": initial_response,
        "revision_count": 0,
    })

    verification_latency = (
        time.perf_counter() - verification_started
    )

    trace = {
        "pipeline": "verified_agentic_rag",
        "initial_response": initial_response.model_dump(
            mode="json"
        ),
        "retrieval_trace": retrieval_trace,
        "verification_history": state.get(
            "verification_history", []
        ),
        "revision_count": state.get("revision_count", 0),
        "revision_error": state.get("revision_error"),
        "verification": state.get("verification", {}),
        "status": state["status"],
        "verification_latency_s": round(
            verification_latency, 3
        ),
        "total_latency_s": round(
            time.perf_counter() - started, 3
        ),
    }

    return state["final_response"], trace