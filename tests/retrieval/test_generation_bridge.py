"""Agentic workflow (Member 2) -> generation layer (Member 3): evidence handoff and parity."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_core")

from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from researchpilot.contracts import ResearchResponse  # noqa: E402
from researchpilot.retrieval import generation as bridge  # noqa: E402
from researchpilot.retrieval.baseline import answer_query  # noqa: E402
from researchpilot.retrieval.config import RetrievalConfig  # noqa: E402
from researchpilot.retrieval.generation import (  # noqa: E402
    PIPELINE_NAME, answer_query_agentic, build_agentic_rag, make_llm_generator,
)
from researchpilot.retrieval.graph import INSUFFICIENT_EVIDENCE_ANSWER, run_retrieval  # noqa: E402
from researchpilot.retrieval.schema import RetrievedPassage  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

Q = "How does Self-RAG decide when to retrieve and critique its generations?"
GOOD_TEXT = "Self-RAG decide when to retrieve using reflection tokens and critique its generations."


def passages(good=True, n=5):
    if good:
        return [RetrievedPassage(i + 1, f"2310.11511v1_p{i + 1}_c1", "2310.11511v1", "Self-RAG", GOOD_TEXT,
                                 i + 1, i + 1, "RAG", 0.9 - i * 0.01, 0.1, {"source_url": "http://arxiv.org/abs/2310.11511"})
                for i in range(n)]
    return [RetrievedPassage(i + 1, f"x{i}", "X", "Unrelated", "protein folding", 1, 1, "LLM", 0.1, 0.9)
            for i in range(n)]


class FakeRetriever:
    def __init__(self, good=True):
        self.good = good
        self.embedder = type("E", (), {"model_name": "fake"})()
        self.calls = 0

    def search(self, query, top_k=5, **_):
        self.calls += 1
        return passages(self.good, top_k or 5)


def llm(*answers):
    return FakeListChatModel(responses=list(answers) or ["Self-RAG emits reflection tokens [1][2]."])


def exploding_llm():
    def boom(_):
        raise AssertionError("LLM must not be called")
    return RunnableLambda(boom)


# ------------------------------------------------------------------ handoff
def test_agentic_answer_is_a_research_response_with_resolved_citations():
    resp = answer_query_agentic(Q, FakeRetriever(), llm("Reflection tokens decide retrieval [1][2]. Also [9]."))
    assert isinstance(resp, ResearchResponse)
    assert resp.pipeline == PIPELINE_NAME and resp.model == "FakeListChatModel"
    assert [c.chunk_id for c in resp.citations] == ["2310.11511v1_p1_c1", "2310.11511v1_p2_c1"]
    assert resp.citations[0].pages == "p. 1" and resp.citations[0].source_url == "http://arxiv.org/abs/2310.11511"
    assert resp.invalid_citation_markers == [9]
    assert len(resp.evidence) == 5 and resp.grounded


def test_parity_with_member3_baseline_when_no_retry_needed():
    """Same passages + same model => identical answer and citations: only retrieval differs."""
    r = FakeRetriever()
    base = answer_query(Q, r, llm(), top_k=5)
    agentic = answer_query_agentic(Q, r, llm(), top_k=5)
    assert agentic.answer == base.answer
    assert [c.model_dump() for c in agentic.citations] == [c.model_dump() for c in base.citations]
    assert [e.chunk_id for e in agentic.evidence] == [e.chunk_id for e in base.evidence]
    assert base.pipeline == "traditional_rag" and agentic.pipeline == "agentic_rag"


def test_retrieval_insufficient_abstains_without_calling_llm():
    resp, trace = answer_query_agentic(Q, FakeRetriever(good=False), exploding_llm(),
                                       RetrievalConfig(max_retries=2), with_trace=True)
    assert resp.insufficient_evidence and resp.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert resp.stop_reason == "insufficient_retrieval" and not resp.grounded
    assert len(resp.evidence) == 5                       # best evidence still shown
    assert trace["retries"] == 2 and trace["evidence_status"] == "insufficient"
    assert len(trace["query_history"]) == 3 and "total_ms" in trace["timings_ms"]


def test_generate_policy_lets_the_model_decide():
    cfg = RetrievalConfig(max_retries=1, insufficient_policy="generate")
    resp = answer_query_agentic(Q, FakeRetriever(good=False), llm("INSUFFICIENT_EVIDENCE: the passages cover protein folding [1]."), cfg)
    assert resp.insufficient_evidence and resp.stop_reason != "insufficient_retrieval"
    assert resp.answer.startswith("the passages cover")


def test_graph_state_carries_response_dict():
    graph = build_agentic_rag(FakeRetriever(), llm(), RetrievalConfig())
    out = run_retrieval(graph, Q)
    assert out["generation"]["response"]["pipeline"] == PIPELINE_NAME
    assert out["answer"] == out["generation"]["response"]["answer"]


def test_rp_generator_path_uses_member3_model_factory(monkeypatch):
    monkeypatch.setenv("RP_LLM_PROVIDER", "fake")
    monkeypatch.setattr(bridge, "_DEFAULT_GENERATOR", None)
    cfg = RetrievalConfig(generator="researchpilot.retrieval.generation:generate")
    from researchpilot.retrieval.graph import build_agentic_pipeline
    out = run_retrieval(build_agentic_pipeline(FakeRetriever(), cfg), Q)
    assert out["generation"]["response"]["citations"][0]["marker"] == 1


def test_make_llm_generator_signature_matches_graph_contract():
    gen = make_llm_generator(llm())
    out = gen(question=Q, evidence=[p.to_dict() for p in passages()], evidence_context="", insufficient_evidence=False)
    assert set(out) >= {"answer", "response"} and out["response"]["query"] == Q


# ------------------------------------------------------------------ scripts
def test_run_agentic_script_and_comparison_with_baseline(tmp_path):
    import run_agentic
    import run_baseline

    qfile = tmp_path / "q.json"
    qfile.write_text(json.dumps({"questions": [{"id": "rag-01", "domain": "RAG", "question": Q},
                                               {"id": "rag-02", "domain": "RAG", "question": "What is Self-RAG?"}]}))
    assert run_baseline.main(["--questions", str(qfile), "--out", str(tmp_path / "b"), "--run-id", "base", "--quiet"],
                             retriever=FakeRetriever(), llm=llm("Answer [1].", "Answer [2].")) == 0
    assert run_agentic.main(["--questions", str(qfile), "--out", str(tmp_path / "a"), "--run-id", "ag", "--quiet",
                             "--compare", str(tmp_path / "b" / "base")],
                            retriever=FakeRetriever(), llm=llm("Answer [1].", "Answer [2]."), cfg=RetrievalConfig()) == 0
    summary = json.loads((tmp_path / "a" / "ag" / "summary.json").read_text())
    assert summary["pipeline"] == "agentic_rag" and summary["n_answered"] == 2
    assert {"mean_retries", "evidence_status", "retrieval_insufficient_rate", "grounded_rate"} <= set(summary)
    rec = json.loads((tmp_path / "a" / "ag" / "answers.jsonl").read_text().splitlines()[0])
    assert rec["id"] == "rag-01" and rec["citations"] and "agentic" in rec
    table = (tmp_path / "a" / "ag" / "comparison.md").read_text()
    assert "Traditional (A)" in table and "| rag-01 |" in table
