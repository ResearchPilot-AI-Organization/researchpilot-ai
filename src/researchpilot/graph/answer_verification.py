"""LangGraph answer verification and bounded revision workflow."""

from typing import TypedDict

from langgraph.graph import START, END, StateGraph

from researchpilot.contracts import ResearchResponse
from researchpilot.intelligence.citations import resolve_citations
from researchpilot.intelligence.prompts import (
    format_context,
    split_insufficient_evidence,
)
from researchpilot.intelligence.verification import verify_answer_hybrid
from researchpilot.intelligence.revision import revise_answer


MAX_REVISIONS = 2


class AnswerVerificationState(TypedDict, total=False):
    response: ResearchResponse
    verification: dict
    revision_count: int
    verification_history: list[dict]
    revision_error: str | None
    status: str
    final_response: ResearchResponse


def build_answer_verification_graph(llm, max_revisions=MAX_REVISIONS):

    if max_revisions < 0:
        raise ValueError("Revision limit cannot be negative.")

    def verify_node(state):
        response = state["response"]

        if not response.evidence or (
            response.stop_reason == "insufficient_retrieval"
        ):
            return {
                "verification": {
                    "passed": False,
                    "feedback": [],
                    "error": None,
                    "abstained": True,
                }
            }

        result = verify_answer_hybrid(
            llm=llm,
            question=response.query,
            answer=response.answer,
            evidence_context=format_context(response.evidence),
            citation_count=len(response.citations),
            invalid_citation_markers=response.invalid_citation_markers,
            insufficient_evidence=response.insufficient_evidence,
        )

        history = state.get("verification_history", []) + [
            {
                "revision": state.get("revision_count", 0),
                "answer": response.answer,
                **result,
            }
        ]

        return {
            "verification": result,
            "verification_history": history,
        }

    def route_after_verification(state):
        result = state["verification"]

        if result["passed"]:
            return "finish"

        if result.get("error") or result.get("abstained"):
            return "finish"

        if state.get("revision_count", 0) >= max_revisions:
            return "finish"

        return "revise"

    def revise_node(state):
        response = state["response"]
        count = state.get("revision_count", 0) + 1

        try:
            revised_text = revise_answer(
                llm=llm,
                question=response.query,
                previous_answer=response.answer,
                evidence_context=format_context(response.evidence),
                feedback=state["verification"]["feedback"],
            )

            insufficient, answer = split_insufficient_evidence(
                revised_text
            )

            citations, invalid = resolve_citations(
                answer,
                response.evidence,
            )

            revised_response = response.model_copy(update={
                "answer": answer,
                "citations": citations,
                "invalid_citation_markers": invalid,
                "insufficient_evidence": insufficient,
                "stop_reason": None,
            })

            return {
                "response": revised_response,
                "revision_count": count,
                "revision_error": None,
            }

        except Exception as exc:
            return {
                "revision_count": count,
                "revision_error": f"{type(exc).__name__}: {exc}",
            }

    def route_after_revision(state):
        if state.get("revision_error"):
            return "finish"

        return "verify"

    def finish_node(state):
        response = state["response"]
        verification = state["verification"]

        if verification["passed"] and not state.get("revision_error"):
            return {
                "status": "accepted",
                "final_response": response,
            }

        abstained = verification.get("abstained", False)

        if abstained:
            answer = "Insufficient retrieved evidence to answer."
            status = "insufficient_retrieval"
        else:
            answer = (
                "The system could not verify a reliable answer "
                "using the available evidence."
            )
            status = "verification_failed"

        final_response = response.model_copy(update={
            "answer": answer,
            "citations": [],
            "invalid_citation_markers": [],
            "stop_reason": status,
        })

        return {
            "status": status,
            "final_response": final_response,
        }

    builder = StateGraph(AnswerVerificationState)

    builder.add_node("verify", verify_node)
    builder.add_node("revise", revise_node)
    builder.add_node("finish", finish_node)

    builder.add_edge(START, "verify")

    builder.add_conditional_edges(
        "verify",
        route_after_verification,
        {
            "revise": "revise",
            "finish": "finish",
        },
    )

    builder.add_conditional_edges(
        "revise",
        route_after_revision,
        {
            "verify": "verify",
            "finish": "finish",
        },
    )

    builder.add_edge("finish", END)

    return builder.compile()