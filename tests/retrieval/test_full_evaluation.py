"""scripts/run_full_evaluation.py: end-to-end on a tiny index with the fake LLM, and verification."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_core")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import run_full_evaluation as rfe  # noqa: E402

from researchpilot.intelligence.model_factory import build_chat_model  # noqa: E402
from researchpilot.retrieval.loader import load_chunks  # noqa: E402
from researchpilot.retrieval.retriever import SemanticRetriever  # noqa: E402
from researchpilot.retrieval.vector_store import ChromaVectorStore  # noqa: E402


def _files(tmp_path):
    gold = tmp_path / "gold.jsonl"
    gold.write_text("\n".join(json.dumps(r) for r in [
        {"query_id": "r1", "query": "dense passage retriever wikipedia index", "domain": "RAG", "relevant_paper_ids": ["P-RAG-1"]},
        {"query_id": "a1", "query": "agent interleaves reasoning traces with tool actions", "domain": "Agentic AI",
         "relevant_paper_ids": ["P-AG-1"]}]))
    hard = tmp_path / "hard.jsonl"
    hard.write_text(json.dumps({"query_id": "hard-r1", "query": "DPR wiki", "domain": "RAG", "relevant_paper_ids": ["P-RAG-1"]}))
    qb = tmp_path / "baseline_q.json"
    qb.write_text(json.dumps({"questions": [{"id": "b1", "domain": "RAG", "question": "How does RAG reduce hallucination?"},
                                            {"id": "b2", "domain": "LLM", "question": "What are scaling laws?"}]}))
    qh = tmp_path / "hard_q.json"
    qh.write_text(json.dumps({"questions": [{"id": "hard-r1", "domain": "RAG", "question": "DPR wiki"}]}))
    return gold, hard, {"baseline": qb, "hard": qh}


@pytest.fixture
def setup(cfg, embedder, tmp_path):
    chunks, _ = load_chunks(cfg)
    store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    store.index_chunks(chunks, embedder)
    return SemanticRetriever(store, embedder), _files(tmp_path)


def test_full_run_verifies_and_summarises(cfg, setup, tmp_path):
    retriever, (gold, hard, qsets) = setup
    res = tmp_path / "results"
    manifest, checks = rfe.run_all(cfg, retriever, build_chat_model("fake"), results=res, question_sets=qsets,
                                   gold_path=gold, hard_path=hard)
    assert all(ok for ok, _ in checks), [m for ok, m in checks if not ok]
    assert {(r["set"], r["variant"]) for r in manifest["generation"]} >= {("baseline", "agentic"), ("hard", "agentic")}
    for run in manifest["generation"]:
        assert run["baseline"]["n_questions"] == run["agentic"]["n_questions"] == run["n"]
    md = (res / "EVALUATION_SUMMARY.md").read_text()
    assert "## Retrieval" in md and "## Generation" in md and "ALL CHECKS PASSED" in md
    assert (res / "retry_on_partial" / "RETRIEVAL_REPORT.md").exists()
    saved = json.loads((res / "evaluation_manifest.json").read_text())
    assert saved["checks"] and all(c["ok"] for c in saved["checks"])


def test_verify_catches_mismatched_question_sets(cfg, setup, tmp_path):
    retriever, (gold, hard, qsets) = setup
    res = tmp_path / "results"
    manifest, _ = rfe.run_all(cfg, retriever, build_chat_model("fake"), results=res, question_sets=qsets,
                              gold_path=gold, hard_path=hard)
    run = next(r for r in manifest["generation"] if r["set"] == "baseline")
    answers = rfe._abs(run["agentic_dir"]) / "answers.jsonl"          # simulate "agentic ran other questions"
    answers.write_text(answers.read_text().splitlines()[0].replace('"b1"', '"llm-01"') + "\n")
    bad = [m for ok, m in rfe.verify(manifest, res) if not ok]
    assert any("same question ids" in m for m in bad)


def test_skip_llm_runs_retrieval_only(cfg, setup, tmp_path):
    retriever, (gold, hard, _) = setup
    manifest, checks = rfe.run_all(cfg, retriever, skip_llm=True, results=tmp_path / "r", gold_path=gold, hard_path=hard)
    assert manifest["generation"] == [] and all(ok for ok, _ in checks)


def _rep(hard_r, hard_m, gold_r, gold_m, rop):
    loop = "agentic loop (rule-based rewrite)"
    return {"config": {"retry_on_partial": rop}, "effectiveness": {
        "gold": {"methods": {"single-shot": {}, loop: {"recall@5": gold_r, "mrr": gold_m}}},
        "hard": {"methods": {"single-shot": {}, loop: {"recall@5": hard_r, "mrr": hard_m}}}}}


@pytest.mark.parametrize("rop_hard,rop_gold,expected", [
    ((0.25, 0.40), (0.52, 0.73), True),     # better on hard, same on gold
    ((0.17, 0.37), (0.52, 0.73), False),    # no gain
    ((0.30, 0.45), (0.45, 0.70), False),    # gain on hard but worse on gold
])
def test_retry_on_partial_decision(rop_hard, rop_gold, expected):
    reports = {"configured": _rep(0.17, 0.37, 0.52, 0.73, False), "retry_on_partial": _rep(*rop_hard, *rop_gold, True)}
    assert rfe.retry_on_partial_helps(reports)[0] is expected
