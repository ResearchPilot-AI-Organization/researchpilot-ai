"""Human approval with bounded human-feedback revision."""

from typing import TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from researchpilot.contracts import ResearchResponse
from researchpilot.graph.human_revision import (
    revise_after_human_feedback,
)


class HumanApprovalState(TypedDict, total=False):
    candidate: dict
    verification_status: str
    review_status: str
    human_feedback: str
    final_response: dict | None
    revision_count: int
    human_revision_count: int
    verification_history: list[dict]
    revision_error: str | None
    human_review_history: list[dict]


def build_human_approval_graph(
    checkpointer=None,
    *,
    llm=None,
    max_revisions=2,
    max_human_revisions=2,
):

    if min(max_revisions, max_human_revisions) < 0:
        raise ValueError("Revision limits cannot be negative.")

    def prepare_node(state):
        return {
            "review_status": "pending",
            "human_feedback": "",
            "final_response": None,
            "revision_count": state.get("revision_count", 0),
            "human_revision_count": state.get(
                "human_revision_count", 0
            ),
            "verification_history": state.get(
                "verification_history", []
            ),
            "human_review_history": [],
            "revision_error": None,
        }

    def route_to_review(state):
        if state["verification_status"] == "accepted":
            return "review"

        return "blocked"

    def blocked_node(state):
        return {
            "review_status": "blocked",
            "final_response": None,
        }

    def review_node(state):
        candidate = state["candidate"]

        decision = interrupt({
            "type": "research_answer_approval",
            "question": candidate["query"],
            "answer": candidate["answer"],
            "citations": candidate.get("citations", []),
            "evidence": candidate.get("evidence", []),
            "options": [
                "approve",
                "reject",
                "request_changes",
            ],
            "revision_count": state.get("revision_count", 0),
            "human_revision_count": state.get(
                "human_revision_count", 0
            ),
        })

        if not isinstance(decision, dict):
            return {
                "review_status": "invalid_decision",
                "final_response": None,
            }

        action = decision.get("action")
        feedback = decision.get("feedback", "")

        if not isinstance(feedback, str):
            return {
                "review_status": "invalid_decision",
                "final_response": None,
            }

        feedback = feedback.strip()

        history = state.get("human_review_history", []) + [
            {
                "action": action,
                "feedback": feedback,
                "answer": candidate["answer"],
            }
        ]

        if action == "approve":
            return {
                "review_status": "approved",
                "human_feedback": feedback,
                "final_response": candidate,
                "human_review_history": history,
            }

        if action == "reject":
            return {
                "review_status": "rejected",
                "human_feedback": feedback,
                "final_response": None,
                "human_review_history": history,
            }

        if action == "request_changes" and feedback:
            return {
                "review_status": "changes_requested",
                "human_feedback": feedback,
                "final_response": None,
                "human_review_history": history,
            }

        return {
            "review_status": "invalid_decision",
            "final_response": None,
        }

    def route_after_review(state):
        if (
            state["review_status"] == "changes_requested"
            and llm is not None
        ):
            return "revise"

        return "end"

    def revise_node(state):
        result = revise_after_human_feedback(
            llm=llm,
            candidate=ResearchResponse.model_validate(
                state["candidate"]
            ),
            feedback=state["human_feedback"],
            revision_count=state.get("revision_count", 0),
            max_revisions=max_revisions,
            human_revision_count=state.get(
                "human_revision_count", 0
            ),
            max_human_revisions=max_human_revisions,
        )

        updates = {
            "revision_count": result["revision_count"],
            "human_revision_count": result[
                "human_revision_count"
            ],
            "verification_history": (
                state.get("verification_history", [])
                + result["verification_history"]
            ),
            "revision_error": result["error"],
            "final_response": None,
        }

        if result["status"] == "ready_for_review":
            updates.update({
                "candidate": result["response"].model_dump(
                    mode="json"
                ),
                "verification_status": "accepted",
                "review_status": "pending",
            })

        else:
            updates["review_status"] = result["status"]

        return updates

    def route_after_revision(state):
        if state["review_status"] == "pending":
            return "review"

        return "end"

    builder = StateGraph(HumanApprovalState)

    builder.add_node("prepare", prepare_node)
    builder.add_node("review", review_node)
    builder.add_node("revise", revise_node)
    builder.add_node("blocked", blocked_node)

    builder.add_edge(START, "prepare")

    builder.add_conditional_edges(
        "prepare",
        route_to_review,
        {
            "review": "review",
            "blocked": "blocked",
        },
    )

    builder.add_conditional_edges(
        "review",
        route_after_review,
        {
            "revise": "revise",
            "end": END,
        },
    )

    builder.add_conditional_edges(
        "revise",
        route_after_revision,
        {
            "review": "review",
            "end": END,
        },
    )

    builder.add_edge("blocked", END)

    if checkpointer is None:
        checkpointer = InMemorySaver()

    return builder.compile(checkpointer=checkpointer)