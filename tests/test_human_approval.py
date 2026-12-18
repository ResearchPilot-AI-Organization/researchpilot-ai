from langgraph.types import Command

from researchpilot.graph.human_approval import (
    build_human_approval_graph,
)


def make_state():
    return {
        "candidate": {
            "query": "What is LoRA?",
            "answer": "LoRA learns low-rank updates [1].",
            "citations": [{"marker": 1}],
            "evidence": [],
        },
        "verification_status": "accepted",
    }


def test_human_approval():
    graph = build_human_approval_graph()

    config = {
        "configurable": {
            "thread_id": "approval-test"
        }
    }

    paused = graph.invoke(make_state(), config=config)

    assert "__interrupt__" in paused
    assert paused["final_response"] is None

    result = graph.invoke(
        Command(resume={"action": "approve"}),
        config=config,
    )

    assert result["review_status"] == "approved"
    assert result["final_response"] is not None


def test_human_rejection():
    graph = build_human_approval_graph()

    config = {
        "configurable": {
            "thread_id": "rejection-test"
        }
    }

    graph.invoke(make_state(), config=config)

    result = graph.invoke(
        Command(resume={
            "action": "reject",
            "feedback": "Evidence is inadequate.",
        }),
        config=config,
    )

    assert result["review_status"] == "rejected"
    assert result["final_response"] is None


def test_human_requests_changes():
    graph = build_human_approval_graph()

    config = {
        "configurable": {
            "thread_id": "revision-test"
        }
    }

    graph.invoke(make_state(), config=config)

    result = graph.invoke(
        Command(resume={
            "action": "request_changes",
            "feedback": "Explain the mechanism in more detail.",
        }),
        config=config,
    )

    assert result["review_status"] == "changes_requested"
    assert result["human_feedback"]
    assert result["final_response"] is None


def test_failed_verification_blocks_approval():
    graph = build_human_approval_graph()

    state = make_state()
    state["verification_status"] = "verification_failed"

    result = graph.invoke(
        state,
        config={
            "configurable": {
                "thread_id": "blocked-test"
            }
        },
    )

    assert "__interrupt__" not in result
    assert result["review_status"] == "blocked"
    assert result["final_response"] is None


def test_invalid_human_decision():
    graph = build_human_approval_graph()

    config = {
        "configurable": {
            "thread_id": "invalid-test"
        }
    }

    graph.invoke(make_state(), config=config)

    result = graph.invoke(
        Command(resume={"action": "unknown"}),
        config=config,
    )

    assert result["review_status"] == "invalid_decision"
    assert result["final_response"] is None