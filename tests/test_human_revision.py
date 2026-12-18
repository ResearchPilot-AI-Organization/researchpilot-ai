from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
)

from researchpilot.graph.human_revision import (
    revise_after_human_feedback,
)

from test_answer_verification import make_response


def test_human_revision_success():
    llm = FakeListChatModel(responses=[
        "LoRA freezes pretrained weights [1].",
        '{"passed": true, "feedback": []}',
    ])

    result = revise_after_human_feedback(
        llm,
        make_response("LoRA reduces parameters [1]."),
        "Explain how LoRA works.",
    )

    assert result["status"] == "ready_for_review"
    assert result["human_revision_count"] == 1
    assert result["revision_count"] == 0
    assert result["response"] is not None


def test_separate_revision_budgets():
    llm = FakeListChatModel(responses=[
        "LoRA freezes pretrained weights [1].",
        '{"passed": true, "feedback": []}',
    ])

    result = revise_after_human_feedback(
        llm,
        make_response("LoRA reduces parameters [1]."),
        "Explain frozen weights.",
        revision_count=2,
        human_revision_count=0,
    )

    assert result["status"] == "ready_for_review"
    assert result["revision_count"] == 2
    assert result["human_revision_count"] == 1


def test_human_revision_limit():
    result = revise_after_human_feedback(
        None,
        make_response("LoRA reduces parameters [1]."),
        "Add more detail.",
        human_revision_count=2,
    )

    assert result["status"] == "revision_limit_reached"
    assert result["human_revision_count"] == 2
    assert result["response"] is None


def test_human_revision_missing_feedback():
    result = revise_after_human_feedback(
        None,
        make_response("LoRA reduces parameters [1]."),
        " ",
    )

    assert result["status"] == "revision_failed"
    assert result["human_revision_count"] == 0


def test_remaining_automated_budget():
    llm = FakeListChatModel(responses=[
        "LoRA reduces parameters without a citation.",
        "LoRA freezes pretrained weights [1].",
        '{"passed": true, "feedback": []}',
    ])

    result = revise_after_human_feedback(
        llm,
        make_response("LoRA reduces parameters [1]."),
        "Explain the mechanism.",
        revision_count=1,
    )

    assert result["status"] == "ready_for_review"
    assert result["revision_count"] == 2
    assert result["human_revision_count"] == 1


def test_unverified_revision_is_withheld():
    llm = FakeListChatModel(responses=[
        "LoRA reduces parameters without a citation.",
    ])

    result = revise_after_human_feedback(
        llm,
        make_response("LoRA reduces parameters [1]."),
        "Explain the mechanism.",
        revision_count=2,
    )

    assert result["status"] == "verification_failed"
    assert result["revision_count"] == 2
    assert result["human_revision_count"] == 1
    assert result["response"] is None