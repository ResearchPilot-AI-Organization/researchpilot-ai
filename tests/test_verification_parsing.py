"""Verifier output handling: the verdict is read from realistic model output and never changed or guessed."""

import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from researchpilot.contracts import EvidenceChunk, ResearchResponse
from researchpilot.graph.answer_verification import build_answer_verification_graph
from researchpilot.intelligence.verification import parse_verdict, verify_answer_semantically

PASS = '{"passed": true, "feedback": []}'


@pytest.mark.parametrize("raw, passed, feedback", [
    (PASS, True, []),
    ("```json\n" + PASS + "\n```", True, []),
    ("Here is my evaluation:\n" + PASS, True, []),
    ('{"passed": false, "feedback": ["Explain how retrieval grounds answers."]}\nThe answer is incomplete.',
     False, ["Explain how retrieval grounds answers."]),
    (PASS + "\n" + PASS, True, []),
    ('{"passed": false, "feedback": [{"issue": "omits mechanism"}]}', False, ["omits mechanism"]),
    ('{"passed": false, "feedback": "The answer omits the mechanism."}', False, ["The answer omits the mechanism."]),
    ('{"passed": "TRUE", "feedback": []}', True, []),
    ('{"passed": true, "feedback": [],}', True, []),
    ('{"note": "x"} then {"passed": true, "feedback": []}', True, []),
])
def test_verdict_is_read_from_realistic_output(raw, passed, feedback):
    assert parse_verdict(raw) == {"passed": passed, "feedback": feedback}


@pytest.mark.parametrize("raw", [
    "The answer looks fine.",
    '{"passed": "maybe", "feedback": []}',
    '{"passed": 1, "feedback": []}',
    '{"passed": false, "feedback": []}',          # a failure must say why
    '{"passed": true, "feedback": [3]}',
    '{"feedback": []}',
])
def test_unreadable_or_incomplete_verdicts_are_rejected(raw):
    with pytest.raises(ValueError):
        parse_verdict(raw)


def test_one_format_retry_then_fail_closed():
    llm = FakeListChatModel(responses=["Looks good to me.", PASS])
    result = verify_answer_semantically(llm, "q", "a", "e")
    assert result["passed"] is True and result["format_retry"] is True and result["error"] is None

    llm = FakeListChatModel(responses=["Looks good to me.", "Yes, it passes."])
    result = verify_answer_semantically(llm, "q", "a", "e")
    assert result["passed"] is False and result["error"] and result["format_retry"] is True


def test_model_failure_is_not_retried():
    class Broken:
        calls = 0

        def invoke(self, messages):
            Broken.calls += 1
            raise RuntimeError("out of memory")

    result = verify_answer_semantically(Broken(), "q", "a", "e")
    assert result["passed"] is False and "out of memory" in result["error"] and Broken.calls == 1


def _response(answer="RAG reduces hallucinations by grounding answers in retrieved text [1]."):
    from researchpilot.intelligence.citations import resolve_citations

    evidence = [EvidenceChunk(marker=1, chunk_id="2501.00269v1_p1_c1", paper_id="2501.00269v1", title="RAG survey",
                              text="Retrieval grounds generation in external documents, reducing hallucination.",
                              page_start=1, page_end=1)]
    citations, invalid = resolve_citations(answer, evidence)
    return ResearchResponse(query="Does RAG reduce hallucinations?", answer=answer, citations=citations,
                            evidence=evidence, invalid_citation_markers=invalid)


def test_wrapped_passing_verdict_no_longer_withholds_a_supported_answer():
    """Before: 'Here is my evaluation: {passed: true}' was a parse error -> 'could not verify'."""
    llm = FakeListChatModel(responses=["Here is my evaluation:\n" + PASS])
    out = build_answer_verification_graph(llm).invoke({"response": _response(), "revision_count": 0})
    assert out["status"] == "accepted" and out["revision_count"] == 0


def test_wrapped_failing_verdict_now_leads_to_revision_not_a_dead_end():
    """Before: a failing verdict followed by prose was a parse error -> finished without revision."""
    llm = FakeListChatModel(responses=[
        '{"passed": false, "feedback": ["Say that RAG reduces but does not eliminate hallucinations."]}\nDone.',
        "RAG reduces, but does not eliminate, hallucinations by grounding answers in retrieved text [1].",
        PASS,
    ])
    out = build_answer_verification_graph(llm).invoke({"response": _response(), "revision_count": 0})
    assert out["status"] == "accepted" and out["revision_count"] == 1
    assert "does not eliminate" in out["final_response"].answer


def test_a_real_rejection_is_still_a_rejection():
    llm = FakeListChatModel(responses=['{"passed": false, "feedback": ["Unsupported claim."]}',
                                       "Same answer [1].", '{"passed": false, "feedback": ["Unsupported claim."]}',
                                       "Same answer [1].", '{"passed": false, "feedback": ["Unsupported claim."]}'])
    out = build_answer_verification_graph(llm).invoke({"response": _response(), "revision_count": 0})
    assert out["status"] == "verification_failed"
    assert json.dumps([h["passed"] for h in out["verification_history"]]) == "[false, false, false]"
