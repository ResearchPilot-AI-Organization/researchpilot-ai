from uuid import uuid4

from langgraph.types import Command
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
)

from researchpilot.graph.human_approval import (
    build_human_approval_graph,
)

from test_answer_verification import make_response


def start_review(graph, revision_count=0):
    config = {
        "configurable": {
            "thread_id": str(uuid4())
        }
    }

    result = graph.invoke({
        "candidate": make_response(
            "LoRA reduces parameters [1]."
        ).model_dump(mode="json"),
        "verification_status": "accepted",
        "revision_count": revision_count,
    }, config)

    assert "__interrupt__" in result

    return result, config


def test_revision_returns_to_human_review():
    llm = FakeListChatModel(responses=[
        "LoRA freezes pretrained weights [1].",
        '{"passed": true, "feedback": []}',
    ])

    graph = build_human_approval_graph(llm=llm)

    initial, config = start_review(graph)

    assert initial["final_response"] is None

    revised = graph.invoke(Command(resume={
        "action": "request_changes",
        "feedback": "Explain frozen weights.",
    }), config)

    assert "__interrupt__" in revised
    assert revised["human_revision_count"] == 1
    assert revised["revision_count"] == 0
    assert revised["final_response"] is None

    assert revised["candidate"]["answer"] == (
        "LoRA freezes pretrained weights [1]."
    )

    final = graph.invoke(Command(resume={
        "action": "approve",
    }), config)

    assert final["review_status"] == "approved"

    assert final["final_response"]["answer"] == (
        "LoRA freezes pretrained weights [1]."
    )


def test_human_revision_budget_enforced():
    llm = FakeListChatModel(responses=[
        "LoRA freezes pretrained weights [1].",
        '{"passed": true, "feedback": []}',
        "LoRA learns low-rank updates [1].",
        '{"passed": true, "feedback": []}',
    ])

    graph = build_human_approval_graph(llm=llm)

    _, config = start_review(graph, revision_count=2)

    for count in (1, 2):
        result = graph.invoke(Command(resume={
            "action": "request_changes",
            "feedback": "Improve the explanation.",
        }), config)

        assert "__interrupt__" in result
        assert result["human_revision_count"] == count
        assert result["revision_count"] == 2

    final = graph.invoke(Command(resume={
        "action": "request_changes",
        "feedback": "Revise again.",
    }), config)

    assert final["review_status"] == "revision_limit_reached"
    assert final["human_revision_count"] == 2
    assert final["final_response"] is None


def test_reject_after_revision():
    llm = FakeListChatModel(responses=[
        "LoRA freezes pretrained weights [1].",
        '{"passed": true, "feedback": []}',
    ])

    graph = build_human_approval_graph(llm=llm)

    _, config = start_review(graph)

    revised = graph.invoke(Command(resume={
        "action": "request_changes",
        "feedback": "Improve the explanation.",
    }), config)

    assert "__interrupt__" in revised

    final = graph.invoke(Command(resume={
        "action": "reject",
    }), config)

    assert final["review_status"] == "rejected"
    assert final["final_response"] is None
    assert len(final["human_review_history"]) == 2


def test_failed_revision_is_withheld():
    llm = FakeListChatModel(responses=[
        "An answer without citations.",
    ])

    graph = build_human_approval_graph(llm=llm)

    _, config = start_review(graph, revision_count=2)

    final = graph.invoke(Command(resume={
        "action": "request_changes",
        "feedback": "Improve the explanation.",
    }), config)

    assert final["review_status"] == "verification_failed"
    assert final["final_response"] is None
    assert final["human_revision_count"] == 1