from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
)

from researchpilot.contracts import ResearchResponse
from researchpilot.graph.answer_verification import (
    build_answer_verification_graph,
)
from researchpilot.intelligence.citations import resolve_citations


def make_response(answer):
    response = ResearchResponse.model_validate({
        "query": "How does LoRA reduce trainable parameters?",
        "answer": answer,
        "evidence": [
            {
                "marker": 1,
                "chunk_id": "lora_chunk_1",
                "paper_id": "2106.09685v2",
                "title": "LoRA",
                "text": (
                    "LoRA freezes pretrained weights and "
                    "learns low-rank updates."
                ),
                "page_start": 1,
                "page_end": 1,
                "source_url": "https://arxiv.org/abs/2106.09685",
                "domain": "LLM",
                "score": 0.90,
            }
        ],
    })

    citations, invalid = resolve_citations(
        answer,
        response.evidence,
    )

    return response.model_copy(update={
        "citations": citations,
        "invalid_citation_markers": invalid,
    })


def test_graph_accepts_valid_answer():
    llm = FakeListChatModel(responses=[
        '{"passed": true, "feedback": []}'
    ])

    graph = build_answer_verification_graph(llm)

    result = graph.invoke({
        "response": make_response(
            "LoRA learns low-rank updates [1]."
        ),
        "revision_count": 0,
    })

    assert result["status"] == "accepted"
    assert result["revision_count"] == 0


def test_graph_revises_missing_citation():
    llm = FakeListChatModel(responses=[
        "LoRA freezes pretrained weights [1].",
        '{"passed": true, "feedback": []}',
    ])

    graph = build_answer_verification_graph(llm)

    result = graph.invoke({
        "response": make_response(
            "LoRA freezes pretrained weights."
        ),
        "revision_count": 0,
    })

    assert result["status"] == "accepted"
    assert result["revision_count"] == 1
    assert len(result["final_response"].citations) == 1
    assert len(result["verification_history"]) == 2


def test_graph_revises_semantic_failure():
    llm = FakeListChatModel(responses=[
        '{"passed": false, "feedback": ["Contradicts evidence."]}',
        "LoRA freezes pretrained weights [1].",
        '{"passed": true, "feedback": []}',
    ])

    graph = build_answer_verification_graph(llm)

    result = graph.invoke({
        "response": make_response(
            "LoRA updates every pretrained parameter [1]."
        ),
        "revision_count": 0,
    })

    assert result["status"] == "accepted"
    assert result["revision_count"] == 1
    assert len(result["verification_history"]) == 2
    assert "freezes" in result["final_response"].answer


def test_graph_enforces_revision_limit():
    llm = FakeListChatModel(responses=[
        "Answer still missing citations.",
        "Answer still missing citations again.",
    ])

    graph = build_answer_verification_graph(
        llm, max_revisions=2
    )

    result = graph.invoke({
        "response": make_response(
            "Initial answer without citations."
        ),
        "revision_count": 0,
    })

    assert result["revision_count"] == 2
    assert result["status"] == "verification_failed"
    assert len(result["verification_history"]) == 3
    assert not result["final_response"].citations


def test_graph_handles_verifier_error():
    llm = FakeListChatModel(responses=[
        "Invalid JSON"
    ])

    graph = build_answer_verification_graph(llm)

    result = graph.invoke({
        "response": make_response("Answer [1]."),
        "revision_count": 0,
    })

    assert result["status"] == "verification_failed"
    assert result["revision_count"] == 0
    assert result["verification"]["error"] is not None


def test_graph_handles_revision_error():
    llm = FakeListChatModel(responses=[
        "   "
    ])

    graph = build_answer_verification_graph(llm)

    result = graph.invoke({
        "response": make_response(
            "Answer without citations."
        ),
        "revision_count": 0,
    })

    assert result["status"] == "verification_failed"
    assert result["revision_error"] is not None


def test_graph_handles_insufficient_retrieval():
    response = make_response("Insufficient evidence.")

    response = response.model_copy(update={
        "evidence": [],
        "citations": [],
        "insufficient_evidence": True,
        "stop_reason": "insufficient_retrieval",
    })

    graph = build_answer_verification_graph(None)

    result = graph.invoke({
        "response": response,
        "revision_count": 0,
    })

    assert result["status"] == "insufficient_retrieval"
    assert result["revision_count"] == 0
    