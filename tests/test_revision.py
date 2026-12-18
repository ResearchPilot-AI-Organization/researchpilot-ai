import pytest

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
)

from researchpilot.intelligence.revision import revise_answer


def test_revision_success():
    revised = (
        "LoRA freezes pretrained weights and learns "
        "low-rank updates [1]."
    )

    llm = FakeListChatModel(responses=[revised])

    result = revise_answer(
        llm=llm,
        question="How does LoRA reduce trainable parameters?",
        previous_answer="LoRA is a fine-tuning method.",
        evidence_context="[1] LoRA freezes pretrained weights.",
        feedback=["Explain the mechanism and cite the evidence."],
    )

    assert result == revised


def test_revision_requires_feedback():
    with pytest.raises(ValueError, match="requires verification"):
        revise_answer(
            llm=None,
            question="Question",
            previous_answer="Answer",
            evidence_context="Evidence",
            feedback=[],
        )


def test_revision_rejects_empty_answer():
    llm = FakeListChatModel(responses=["   "])

    with pytest.raises(ValueError, match="empty or invalid"):
        revise_answer(
            llm=llm,
            question="Question",
            previous_answer="Answer",
            evidence_context="Evidence",
            feedback=["Improve the answer."],
        )
        