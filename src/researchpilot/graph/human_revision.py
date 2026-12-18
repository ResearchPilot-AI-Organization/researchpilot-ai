"""Human-feedback revision with separate revision budgets."""

from researchpilot.contracts import ResearchResponse
from researchpilot.intelligence.revision import revise_answer
from researchpilot.intelligence.citations import resolve_citations

from researchpilot.intelligence.prompts import (
    format_context,
    split_insufficient_evidence,
)

from researchpilot.graph.answer_verification import (
    build_answer_verification_graph,
)


def revise_after_human_feedback(
    llm,
    candidate: ResearchResponse,
    feedback: str,
    revision_count: int = 0,
    max_revisions: int = 2,
    human_revision_count: int = 0,
    max_human_revisions: int = 2,
) -> dict:

    if min(
        revision_count,
        max_revisions,
        human_revision_count,
        max_human_revisions,
    ) < 0:
        raise ValueError("Revision counts cannot be negative.")

    if human_revision_count >= max_human_revisions:
        return {
            "status": "revision_limit_reached",
            "response": None,
            "revision_count": revision_count,
            "human_revision_count": human_revision_count,
            "verification_history": [],
            "error": None,
        }

    if not feedback.strip():
        return {
            "status": "revision_failed",
            "response": None,
            "revision_count": revision_count,
            "human_revision_count": human_revision_count,
            "verification_history": [],
            "error": "Human feedback is required.",
        }

    human_count = human_revision_count + 1

    try:
        revised_text = revise_answer(
            llm=llm,
            question=candidate.query,
            previous_answer=candidate.answer,
            evidence_context=format_context(
                candidate.evidence
            ),
            feedback=[feedback],
        )

        insufficient, answer = split_insufficient_evidence(
            revised_text
        )

        citations, invalid = resolve_citations(
            answer,
            candidate.evidence,
        )

        revised_response = candidate.model_copy(update={
            "answer": answer,
            "citations": citations,
            "invalid_citation_markers": invalid,
            "insufficient_evidence": insufficient,
            "stop_reason": None,
        })

        graph = build_answer_verification_graph(
            llm,
            max_revisions=max_revisions,
        )

        state = graph.invoke({
            "response": revised_response,
            "revision_count": revision_count,
        })

        accepted = state["status"] == "accepted"

        return {
            "status": (
                "ready_for_review"
                if accepted
                else state["status"]
            ),
            "response": (
                state["final_response"]
                if accepted
                else None
            ),
            "revision_count": state["revision_count"],
            "human_revision_count": human_count,
            "verification_history": state.get(
                "verification_history", []
            ),
            "error": (
                state.get("revision_error")
                or state.get("verification", {}).get("error")
            ),
        }

    except Exception as exc:
        return {
            "status": "revision_failed",
            "response": None,
            "revision_count": revision_count,
            "human_revision_count": human_count,
            "verification_history": [],
            "error": f"{type(exc).__name__}: {exc}",
        }