from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
)

from researchpilot.intelligence.verification import (
    check_answer_rules,
    verify_answer_semantically,
)
from researchpilot.intelligence.verification import (
    verify_answer_hybrid,
)

def test_valid_answer():
    assert check_answer_rules("Answer [1].", 1, []) == []


def test_missing_citations():
    issues = check_answer_rules("Answer without sources.", 0, [])
    assert "The answer contains no valid citations." in issues


def test_invalid_citations():
    issues = check_answer_rules("Answer [9].", 0, [9])
    assert "Invalid citation markers: [9]" in issues


def test_empty_answer():
    issues = check_answer_rules("   ", 0, [])
    assert "The answer is empty." in issues


def test_insufficient_evidence():
    issues = check_answer_rules(
        "Insufficient evidence to answer.",
        0,
        [],
        insufficient_evidence=True,
    )
    assert issues == []


def test_semantic_verification_pass():
    llm = FakeListChatModel(responses=[
        '{"passed": true, "feedback": []}'
    ])

    result = verify_answer_semantically(
        llm,
        "What is LoRA?",
        "LoRA learns low-rank updates [1].",
        "[1] LoRA learns low-rank weight updates.",
    )

    assert result["passed"] is True
    assert result["error"] is None


def test_semantic_verification_fail():
    llm = FakeListChatModel(responses=[
        '{"passed": false, "feedback": ["Unsupported claim."]}'
    ])

    result = verify_answer_semantically(
        llm, "Question", "Answer", "Evidence"
    )

    assert result["passed"] is False
    assert "Unsupported claim." in result["feedback"]


def test_semantic_verification_invalid_json():
    llm = FakeListChatModel(responses=[
        "This is not valid JSON."
    ])

    result = verify_answer_semantically(
        llm, "Question", "Answer", "Evidence"
    )

    assert result["passed"] is False
    assert result["error"] is not None


def test_semantic_verification_missing_feedback():
    llm = FakeListChatModel(responses=[
        '{"passed": false, "feedback": []}'
    ])

    result = verify_answer_semantically(
        llm, "Question", "Answer", "Evidence"
    )

    assert result["passed"] is False
    assert result["error"] is not None
def test_hybrid_rule_failure():
    result = verify_answer_hybrid(
        llm=None,
        question="What is LoRA?",
        answer="LoRA reduces trainable parameters.",
        evidence_context="[1] LoRA learns low-rank updates.",
        citation_count=0,
        invalid_citation_markers=[],
    )

    assert result["passed"] is False
    assert result["semantic_checked"] is False
    assert result["rule_issues"]


def test_hybrid_semantic_failure():
    llm = FakeListChatModel(responses=[
        '{"passed": false, "feedback": ["Unsupported claim."]}'
    ])

    result = verify_answer_hybrid(
        llm=llm,
        question="What is LoRA?",
        answer="LoRA updates every parameter [1].",
        evidence_context="[1] LoRA freezes pretrained weights.",
        citation_count=1,
        invalid_citation_markers=[],
    )

    assert result["passed"] is False
    assert result["semantic_checked"] is True
    assert not result["rule_issues"]


def test_hybrid_success():
    llm = FakeListChatModel(responses=[
        '{"passed": true, "feedback": []}'
    ])

    result = verify_answer_hybrid(
        llm=llm,
        question="What is LoRA?",
        answer="LoRA learns low-rank updates [1].",
        evidence_context="[1] LoRA learns low-rank updates.",
        citation_count=1,
        invalid_citation_markers=[],
    )

    assert result["passed"] is True
    assert result["semantic_checked"] is True
    assert result["feedback"] == []