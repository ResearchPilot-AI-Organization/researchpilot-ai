"""Main orchestration graph: routing, research path, verification, clarification and human approval."""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

from researchpilot.graph import orchestrator as orch  # noqa: E402
from researchpilot.graph.orchestrator import (  # noqa: E402
    CAPABILITIES_ANSWER, OUT_OF_SCOPE_ANSWER, build_research_assistant, classify_rules,
    merge_clarification, pending, resume, start, summarize,
)
from researchpilot.retrieval.config import RetrievalConfig  # noqa: E402
from researchpilot.retrieval.schema import RetrievedPassage  # noqa: E402

Q = "How does Self-RAG decide when to retrieve and critique its generations?"
GOOD_TEXT = "Self-RAG decide when to retrieve using reflection tokens and critique its generations."
PASS = '{"passed": true, "feedback": []}'
FAIL = '{"passed": false, "feedback": ["Explain the mechanism."]}'


# ------------------------------------------------------------------ test doubles
class FakeRetriever:
    def __init__(self, good=True):
        self.good, self.calls, self.queries = good, 0, []

    def search(self, query, top_k=5, **_):
        self.calls += 1
        self.queries.append(query)
        n = top_k or 5
        if self.good:
            return [RetrievedPassage(i + 1, f"2310.11511v1_p{i + 1}_c1", "2310.11511v1", "Self-RAG", GOOD_TEXT,
                                     i + 1, i + 1, "RAG", 0.9 - i * 0.01, 0.1, {}) for i in range(n)]
        return [RetrievedPassage(i + 1, f"x{i}", "X", "Unrelated", "protein folding", 1, 1, "LLM", 0.1, 0.9, {})
                for i in range(n)]


class ScriptedLLM(BaseChatModel):
    """Answers by prompt type, so one model can play generator, verifier, reviser and router."""
    model: str = "scripted"
    script: dict = {}
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def kind(self, messages) -> str:
        system = str(messages[0].content) if messages else ""
        if "You route questions" in system:
            return "router"
        if "general question" in system:
            return "general"
        if "strict scientific research answer verifier" in system:
            return "verify"
        if "revision agent" in system:
            return "revise"
        return "answer"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        kind = self.kind(messages)
        self.calls.append(kind)
        replies = self.script.get(kind)
        if not replies:
            raise AssertionError(f"unexpected {kind} call")
        text = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(text, Exception):
            raise text
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def scripted(**script) -> ScriptedLLM:
    defaults = {"answer": ["Self-RAG emits reflection tokens to decide retrieval [1][2]."], "verify": [PASS]}
    defaults.update(script)
    return ScriptedLLM(script={k: list(v) for k, v in defaults.items()}, calls=[])


def assistant(retriever=None, llm=None, **kw):
    return build_research_assistant(retriever or FakeRetriever(), llm or scripted(),
                                    kw.pop("cfg", RetrievalConfig(max_retries=2)), **kw)


# ------------------------------------------------------------------ routing rules
@pytest.mark.parametrize("question, route", [
    (Q, "research"),
    ("Compare LoRA and QLoRA for fine-tuning", "research"),
    ("What are scaling laws for language models?", "research"),
    ("hello!", "general"),
    ("What can you do?", "general"),
    ("tell me more", "ambiguous"),
    ("how does it work?", "ambiguous"),
    ("", "ambiguous"),
    ("What's the weather in Cairo tomorrow?", "out_of_scope"),
    ("Give me a recipe for koshari", "out_of_scope"),
    ("What is the capital of Peru?", None),        # unsure -> LLM router or default
])
def test_rule_router(question, route):
    assert classify_rules(question)[0] == route


def test_merge_clarification():
    assert merge_clarification("how does it work?", "Self-RAG") == "how does it work? (Self-RAG)"
    assert merge_clarification("how does it work?", "Self-RAG retrieval decisions") == \
        "how does it work? (Self-RAG retrieval decisions)"
    full = "How does Self-RAG decide when to retrieve?"
    assert merge_clarification("tell me more", full) == full


# ------------------------------------------------------------------ research path
def test_research_path_pauses_for_approval_then_releases_answer():
    llm, retriever = scripted(), FakeRetriever()
    graph = assistant(retriever, llm)
    result, config = start(graph, Q)

    request = pending(result)
    assert request["type"] == "research_answer_approval"          # same payload as Member 3's HITL graph
    assert request["options"] == ["approve", "reject", "request_changes"]
    assert request["citations"] and request["evidence"]
    assert result.get("final_response") is None                     # nothing released before approval

    result = resume(graph, config, {"action": "approve"})
    assert result["status"] == "approved" and pending(result) is None
    final = result["final_response"]
    assert final["pipeline"] == "research_assistant" and final["citations"][0]["chunk_id"] == "2310.11511v1_p1_c1"
    assert result["path"] == ["route_query:research", "retrieve:sufficient", "finalize_retrieval", "generate",
                              "verify_answer:accepted", "human_review:approved", "finish"]
    assert llm.calls == ["answer", "verify"] and retriever.calls == 1


def test_approval_can_be_switched_off():
    result, _ = start(assistant(require_approval=False), Q)
    assert pending(result) is None and result["status"] == "answered"
    assert result["final_response"]["answer"].startswith("Self-RAG emits")


def test_insufficient_evidence_abstains_without_generation_or_review():
    llm, retriever = scripted(), FakeRetriever(good=False)
    result, _ = start(assistant(retriever, llm), Q)
    assert pending(result) is None
    assert result["status"] == "insufficient_retrieval"
    assert result["final_response"]["citations"] == []
    assert retriever.calls == 3 and result["retry_count"] == 2          # bounded retry loop ran
    assert result["path"][1:6] == ["retrieve:insufficient", "rewrite_query", "retrieve:insufficient",
                                   "rewrite_query", "retrieve:insufficient"]
    assert llm.calls == []                                               # no generation, no verification


def test_member1_transformer_is_used_for_rewrites():
    seen = []

    def transform(question, previous, feedback):
        seen.append(previous)
        return f"{question} rewritten {len(seen)}"

    retriever = FakeRetriever(good=False)
    start(assistant(retriever, transformer=transform), Q)
    assert len(seen) == 2 and retriever.queries[1].endswith("rewritten 1")


def test_failed_verification_is_revised_automatically_before_review():
    llm = scripted(verify=[FAIL, PASS], revise=["Reflection tokens trigger retrieval and critique [1]."])
    result, _ = start(assistant(llm=llm), Q)
    assert pending(result)["answer"] == "Reflection tokens trigger retrieval and critique [1]."
    assert result["revision_count"] == 1 and llm.calls == ["answer", "verify", "revise", "verify"]


def test_unverifiable_answer_is_never_shown_for_approval():
    llm = scripted(verify=[FAIL], revise=["Still vague [1]."])
    result, _ = start(assistant(llm=llm, max_revisions=1), Q)
    assert pending(result) is None and result["status"] == "verification_failed"
    assert "could not verify" in result["final_response"]["answer"]


def test_separate_verifier_model():
    generator = scripted(verify=[AssertionError("generator must not verify")])
    verifier = scripted(answer=[AssertionError("verifier must not generate")])
    result, _ = start(assistant(llm=generator, verifier_llm=verifier, require_approval=False), Q)
    assert result["status"] == "answered"
    assert generator.calls == ["answer"] and verifier.calls == ["verify"]


# ------------------------------------------------------------------ human review
def test_request_changes_revises_and_returns_to_review():
    llm = scripted(revise=["Self-RAG predicts a retrieve token before generating [1]."])
    graph = assistant(llm=llm)
    _, config = start(graph, Q)

    result = resume(graph, config, {"action": "request_changes", "feedback": "Explain the retrieve token."})
    assert pending(result)["answer"] == "Self-RAG predicts a retrieve token before generating [1]."
    assert result["human_revision_count"] == 1

    result = resume(graph, config, {"action": "approve"})
    assert result["status"] == "approved"
    assert result["final_response"]["answer"].startswith("Self-RAG predicts")
    assert result["path"][-4:] == ["human_review:changes_requested", "revise_with_feedback:ready_for_review",
                                   "human_review:approved", "finish"]


def test_reject_releases_nothing():
    graph = assistant()
    _, config = start(graph, Q)
    result = resume(graph, config, {"action": "reject", "feedback": "Wrong paper."})
    assert result["status"] == "rejected" and result["final_response"] is None


def test_human_revision_budget_is_bounded():
    llm = scripted(revise=["Revised [1]."])
    graph = assistant(llm=llm, max_human_revisions=1)
    _, config = start(graph, Q)
    resume(graph, config, {"action": "request_changes", "feedback": "More detail."})
    result = resume(graph, config, {"action": "request_changes", "feedback": "Even more."})
    assert result["status"] == "revision_limit_reached" and result["final_response"] is None


def test_invalid_decision():
    graph = assistant()
    _, config = start(graph, Q)
    result = resume(graph, config, {"action": "maybe"})
    assert result["status"] == "invalid_decision" and result["final_response"] is None


# ------------------------------------------------------------------ other routes
def test_ambiguous_question_asks_for_clarification_then_researches():
    retriever = FakeRetriever()
    graph = assistant(retriever)
    result, config = start(graph, "how does it work?")
    request = pending(result)
    assert request["type"] == "clarification" and "too vague" in request["clarification_question"]
    assert retriever.calls == 0

    result = resume(graph, config, "Self-RAG retrieval decisions")
    assert pending(result)["type"] == "research_answer_approval"
    assert result["question"] == "how does it work? (Self-RAG retrieval decisions)"
    assert result["original_question"] == "how does it work?"
    assert result["path"][:3] == ["route_query:ambiguous", "clarify", "route_query:research"]


def test_clarification_is_bounded():
    retriever = FakeRetriever()
    graph = assistant(retriever, max_clarifications=1, require_approval=False)
    _, config = start(graph, "tell me more")
    result = resume(graph, config, "it")                        # still vague: no second question
    assert pending(result) is None and result["route"] == "research" and retriever.calls >= 1
    assert result["clarification_count"] == 1

    result, _ = start(assistant(max_clarifications=0, require_approval=False), "tell me more")
    assert result["route"] == "research" and "clarification limit" in result["route_reason"]


def test_non_interactive_mode_returns_the_clarification_question():
    result, _ = start(assistant(interactive=False), "tell me more")
    assert pending(result) is None and result["status"] == "needs_clarification"
    assert "too vague" in summarize(result)["answer"]


def test_greeting_and_out_of_scope_skip_retrieval_and_the_llm():
    llm, retriever = scripted(), FakeRetriever()
    graph = assistant(retriever, llm)
    hello, _ = start(graph, "hello")
    weather, _ = start(graph, "What's the weather in Cairo tomorrow?")
    assert hello["status"] == "answered_general" and hello["final_response"]["answer"] == CAPABILITIES_ANSWER
    assert weather["status"] == "out_of_scope" and weather["final_response"]["answer"] == OUT_OF_SCOPE_ANSWER
    assert retriever.calls == 0 and llm.calls == []


def test_llm_router_decides_unclear_questions():
    router = scripted(router=['{"route": "general", "reason": "general knowledge"}'],
                      general=["Lima is the capital of Peru."])
    llm = scripted(general=["Lima is the capital of Peru."])
    result, _ = start(assistant(llm=llm, router_llm=router), "What is the capital of Peru?")
    assert result["route_source"] == "llm" and result["status"] == "answered_general"
    assert result["final_response"]["answer"].startswith("Lima") and result["final_response"]["citations"] == []


def test_router_failure_or_no_router_defaults_to_research():
    broken = scripted(router=["not json"])
    result, _ = start(assistant(router_llm=broken, require_approval=False), "What is the capital of Peru?")
    assert result["route"] == "research" and result["route_source"] == "default"
    result, _ = start(assistant(require_approval=False), "What is the capital of Peru?")
    assert result["route"] == "research"


# ------------------------------------------------------------------ helpers
def test_summary_is_json_serialisable_and_has_timings():
    graph = assistant()
    result, config = start(graph, Q)
    assert summarize(result)["status"] == "waiting_for_approval"
    result = resume(graph, config, {"action": "approve"})
    s = summarize(result)
    json.dumps(s)
    assert s["released"] and s["references"][0].startswith("[1] Self-RAG")
    assert s["retrieval"]["evidence_status"] == "sufficient"
    assert {"route_query", "retrieve", "generate", "verify_answer", "total_ms"} <= set(s["timings_ms"])


def test_negative_limits_rejected():
    with pytest.raises(ValueError):
        assistant(max_clarifications=-1)


def test_exported_api():
    assert {"build_research_assistant", "start", "resume", "pending", "summarize"} <= set(dir(orch))


# ------------------------------------------------------------------ real question sets + runner script
ROOT = Path(__file__).resolve().parents[2]


def _eval_questions():
    qs = []
    base = ROOT / "eval/baseline_questions.json"
    if base.exists():
        qs += [q["question"] for q in json.loads(base.read_text(encoding="utf-8"))["questions"]]
    for name in ["gold_queries.jsonl", "hard_queries.jsonl"]:
        f = ROOT / "eval" / name
        if f.exists():
            qs += [(d.get("query") or d.get("question")) for d in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if d]
    return qs


def test_every_evaluation_question_takes_the_research_path():
    qs = _eval_questions()
    if not qs:
        pytest.skip("eval question files not present")
    routed = {q: classify_rules(q)[0] for q in qs}
    assert all(r in {"research", None} for r in routed.values()), [q for q, r in routed.items() if r not in {"research", None}]


def _script():
    spec = importlib.util.spec_from_file_location("run_research_assistant", ROOT / "scripts/run_research_assistant.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_batch_runner_writes_results_and_summary(tmp_path):
    script = _script()
    qfile = tmp_path / "q.json"
    qfile.write_text(json.dumps({"questions": [
        {"id": "a", "question": Q}, {"id": "b", "question": "hello"},
        {"id": "c", "question": "tell me more"}, {"id": "d", "question": "Give me a recipe for koshari"}]}))
    graph = assistant(interactive=False)
    out = script.run_batch(graph, script.load_questions(qfile), None, tmp_path / "run")
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["approved", "answered_general", "needs_clarification", "out_of_scope"]
    summary = (out / "summary.md").read_text()
    assert "| research | 1 |" in summary and "Answers with citations: 1 / 4" in summary


def test_graph_can_be_drawn():
    mermaid = assistant().get_graph().draw_mermaid()
    for node in ["route_query", "clarify", "retrieve", "rewrite_query", "verify_answer", "human_review", "finish"]:
        assert node in mermaid
