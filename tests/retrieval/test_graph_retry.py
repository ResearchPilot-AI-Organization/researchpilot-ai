"""Retry-loop tests: grading, bounded retry, Member-1 transformer hook, fusion, integration."""

import pytest

pytest.importorskip("langgraph")

from langgraph.graph import END, START, StateGraph  # noqa: E402

from researchpilot.retrieval.evaluation import EvalQuery, evaluate  # noqa: E402
from researchpilot.retrieval.graph import (  # noqa: E402
    GRADE_INSUFFICIENT, GRADE_PARTIAL, GRADE_SUFFICIENT, GraderConfig, GraphRetriever, RetrievalNodes,
    RetrievalState, add_retrieval_nodes, build_retrieval_graph, grade_passages, rrf_fuse,
    rule_based_transform, run_retrieval,
)
from researchpilot.retrieval.loader import load_chunks  # noqa: E402
from researchpilot.retrieval.retriever import SemanticRetriever  # noqa: E402
from researchpilot.retrieval.schema import RetrievedPassage  # noqa: E402
from researchpilot.retrieval.vector_store import ChromaVectorStore  # noqa: E402


def P(cid, score, rank, title="Some paper", text="some text", paper="P1"):
    return RetrievedPassage(rank, cid, paper, title, text, 1, 1, "RAG", score, 1 - score)


class FakeRetriever:
    """Returns scripted results per query and records every call."""

    def __init__(self, script=None, default_score=0.3):
        self.script = script or {}
        self.default_score = default_score
        self.calls = []
        self.embedder = type("E", (), {"model_name": "fake"})()

    def search(self, query, top_k=5, domain=None, **_):
        self.calls.append({"query": query, "top_k": top_k, "domain": domain})
        if query in self.script:
            return self.script[query][:top_k]
        return [P(f"{query[:12]}::{i}", self.default_score - i * 0.01, i + 1) for i in range(top_k)]


GOOD_TEXT = "retrieval augmented generation reduces hallucination by grounding"


def good_results(n=5):
    return [P(f"good::{i}", 0.9 - i * 0.01, i + 1, title="RAG paper", text=GOOD_TEXT) for i in range(n)]


QUESTION = "How does retrieval augmented generation reduce hallucination?"


# ----------------------------------------------------------------------------- grading
def test_grade_levels():
    g = GraderConfig(sufficient_score=0.7, partial_score=0.5, min_term_coverage=0.5)
    good = [p.to_dict() for p in good_results()]
    assert grade_passages(QUESTION, good, g)[0] == GRADE_SUFFICIENT
    weak = [P("w", 0.6, 1).to_dict()]
    assert grade_passages(QUESTION, weak, g)[0] == GRADE_PARTIAL
    assert grade_passages(QUESTION, [P("w", 0.2, 1).to_dict()], g)[0] == GRADE_INSUFFICIENT
    assert grade_passages(QUESTION, [], g)[0] == GRADE_INSUFFICIENT


def test_high_score_but_low_coverage_is_not_sufficient():
    g = GraderConfig(0.7, 0.5, 0.5)
    off_topic = [P("x", 0.95, 1, title="Unrelated", text="protein folding").to_dict()]
    grade, _, feedback = grade_passages(QUESTION, off_topic, g)
    assert grade == GRADE_PARTIAL and "missing terms" in feedback


# ----------------------------------------------------------------------------- loop behaviour
def test_sufficient_first_try_stops_without_rewrite():
    r = FakeRetriever({QUESTION: good_results()})
    out = run_retrieval(build_retrieval_graph(r), QUESTION, top_k=5)
    assert out["retrieval_grade"] == GRADE_SUFFICIENT
    assert out["retry_count"] == 0 and len(r.calls) == 1
    assert [p["chunk_id"] for p in out["retrieved_passages"]] == [f"good::{i}" for i in range(5)]


@pytest.mark.parametrize("max_retries", [0, 1, 2, 3])
def test_retry_is_bounded(max_retries):
    r = FakeRetriever()   # always low scores -> insufficient
    out = run_retrieval(build_retrieval_graph(r), QUESTION, top_k=5, max_retries=max_retries)
    assert out["retry_count"] == max_retries
    assert len(r.calls) == max_retries + 1
    assert len(out["query_history"]) == max_retries + 1
    assert len(set(out["query_history"])) == max_retries + 1      # never repeats a query
    assert len(out["retrieved_passages"]) == 5


def test_rewrite_recovers_when_second_query_is_good():
    def transformer(question, previous, feedback):
        return "rag hallucination grounding"
    r = FakeRetriever({"rag hallucination grounding": good_results()})
    out = run_retrieval(build_retrieval_graph(r, transformer), QUESTION, top_k=5)
    assert out["retrieval_grade"] == GRADE_SUFFICIENT and out["retry_count"] == 1
    assert out["query_history"] == [QUESTION, "rag hallucination grounding"]
    assert any(p["chunk_id"].startswith("good::") for p in out["retrieved_passages"])


def test_member1_transformer_receives_question_previous_query_and_feedback():
    seen = []

    def transformer(question, previous, feedback):
        seen.append((question, previous, feedback))
        return f"rewrite {len(seen)}"
    run_retrieval(build_retrieval_graph(FakeRetriever(), transformer), QUESTION, max_retries=2)
    assert len(seen) == 2
    assert seen[0][0] == QUESTION and seen[0][1] == QUESTION and "top1=" in seen[0][2]
    assert seen[1][1] == "rewrite 1"


def test_transformer_failure_falls_back_and_is_recorded():
    def broken(*_):
        raise RuntimeError("LLM timeout")
    out = run_retrieval(build_retrieval_graph(FakeRetriever(), broken), QUESTION, max_retries=1)
    assert out["retry_count"] == 1 and len(out["query_history"]) == 2
    assert any("LLM timeout" in e for e in out["errors"])


def test_transformer_returning_duplicate_query_falls_back():
    out = run_retrieval(build_retrieval_graph(FakeRetriever(), lambda q, p, f: q), QUESTION, max_retries=1)
    assert out["query_history"][1] != QUESTION


def test_domain_filter_widened_on_last_retry():
    r = FakeRetriever()
    run_retrieval(build_retrieval_graph(r), QUESTION, domain="RAG", max_retries=2)
    assert [c["domain"] for c in r.calls] == ["RAG", "RAG", None]


def test_metadata_survives_the_loop():
    r = FakeRetriever()
    out = run_retrieval(build_retrieval_graph(r), QUESTION, max_retries=1)
    p = out["retrieved_passages"][0]
    assert {"chunk_id", "paper_id", "title", "page_start", "page_end", "pages", "domain", "citation"} <= set(p)


# ----------------------------------------------------------------------------- fusion
def test_rrf_keeps_original_top_hit_against_duplicate_rewrites():
    original = [P("orig", 0.5, 1).to_dict(), P("a", 0.4, 2).to_dict()]
    rewrite = [P("dup", 0.6, 1).to_dict(), P("a", 0.5, 2).to_dict()]
    fused = rrf_fuse([original, rewrite, rewrite], top_k=3)
    assert fused[0]["chunk_id"] in {"orig", "a"}
    assert [p["rank"] for p in fused] == [1, 2, 3]
    assert len({p["chunk_id"] for p in fused}) == 3


def test_rrf_promotes_passage_found_by_every_attempt():
    a1 = [P("x", 0.5, 1).to_dict(), P("common", 0.45, 2).to_dict()]
    a2 = [P("y", 0.5, 1).to_dict(), P("common", 0.45, 2).to_dict()]
    assert rrf_fuse([a1, a2], top_k=1)[0]["chunk_id"] == "common"


def test_rule_based_transform_never_repeats_history():
    hist = [QUESTION]
    for _ in range(4):
        q = rule_based_transform(QUESTION, hist[-1], "top1=0.2; missing terms: grounding", hist, ["RAG survey"])
        assert q not in hist
        hist.append(q)


# ----------------------------------------------------------------------------- integration
def test_add_retrieval_nodes_into_parent_graph():
    r = FakeRetriever({QUESTION: good_results()})

    class Parent(RetrievalState, total=False):
        answer: str

    def route_in(state):  # stands in for Member 1's routing node
        return {"top_k": 3}

    def generate(state):  # stands in for Member 3's generation node
        return {"answer": f"{len(state['retrieved_passages'])} passages"}

    b = StateGraph(Parent)
    b.add_node("route", route_in)
    b.add_node("generate", generate)
    b.add_edge(START, "route")
    b.add_edge("route", add_retrieval_nodes(b, RetrievalNodes(r), next_node="generate"))
    b.add_edge("generate", END)
    out = b.compile().invoke({"question": QUESTION})
    assert out["answer"] == "3 passages" and out["retrieval_grade"] == GRADE_SUFFICIENT


def test_end_to_end_with_real_chroma_and_eval(cfg, embedder):
    chunks, _ = load_chunks(cfg)
    store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    store.index_chunks(chunks, embedder)
    base = SemanticRetriever(store, embedder)
    graph = build_retrieval_graph(base)
    out = run_retrieval(graph, "dense passage retriever wikipedia index", top_k=3, domain="RAG")
    assert len(out["retrieved_passages"]) == 3
    assert out["retrieved_passages"][0]["paper_id"] == "P-RAG-1"
    report = evaluate(GraphRetriever(graph, base),
                      [EvalQuery("q", "agent interleaves reasoning with tool actions", relevant_paper_ids={"P-AG-1"})],
                      ks=[5])
    assert report["overall"]["recall@5"] == 1.0
