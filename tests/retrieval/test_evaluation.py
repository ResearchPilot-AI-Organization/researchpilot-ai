import json

import pytest

from researchpilot.retrieval.cli import main as cli_main
from researchpilot.retrieval.evaluation import (
    EvalQuery, evaluate, hit_at_k, load_eval_set, make_smoke_eval_set, precision_at_k,
    recall_at_k, reciprocal_rank, score_query,
)
from researchpilot.retrieval.loader import load_chunks
from researchpilot.retrieval.retriever import SemanticRetriever
from researchpilot.retrieval.schema import RetrievedPassage
from researchpilot.retrieval.vector_store import ChromaVectorStore


def _p(rank, chunk_id, paper_id):
    return RetrievedPassage(rank, chunk_id, paper_id, "T", "x", 1, 1, "RAG", 0.9, 0.1)


def test_metric_formulas():
    rel = [False, True, False, True, False]
    keys = ["a", "b", "c", "d", "e"]
    assert recall_at_k(rel, keys, {"b", "d", "z"}, 5) == pytest.approx(2 / 3)
    assert precision_at_k(rel, 5) == pytest.approx(0.4)
    assert hit_at_k(rel, 1) == 0.0 and hit_at_k(rel, 2) == 1.0
    assert reciprocal_rank(rel) == 0.5
    assert reciprocal_rank([False] * 5) == 0.0


def test_paper_level_recall_counts_distinct_papers():
    q = EvalQuery("q", "x", relevant_paper_ids={"P1", "P2"})
    res = [_p(1, "P1::0", "P1"), _p(2, "P1::1", "P1"), _p(3, "X::0", "X"), _p(4, "X::1", "X"), _p(5, "X::2", "X")]
    row = score_query(q, res, ks=[5])
    assert row["level"] == "paper"
    assert row["recall@5"] == 0.5          # 1 of 2 papers found (duplicates don't count twice)
    assert row["precision@5"] == 0.4       # 2 of 5 retrieved chunks are from relevant papers
    assert row["mrr"] == 1.0


def test_chunk_level_takes_priority_in_auto():
    q = EvalQuery("q", "x", relevant_chunk_ids={"P1::1"}, relevant_paper_ids={"P1"})
    res = [_p(1, "P1::0", "P1"), _p(2, "P1::1", "P1")]
    row = score_query(q, res, ks=[1, 2])
    assert row["level"] == "chunk" and row["mrr"] == 0.5 and row["recall@1"] == 0.0


def test_end_to_end_evaluate(cfg, embedder, tmp_path):
    chunks, _ = load_chunks(cfg)
    store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    store.index_chunks(chunks, embedder)
    retriever = SemanticRetriever(store, embedder)
    queries = [
        EvalQuery("r1", "dense passage retriever wikipedia index", relevant_paper_ids={"P-RAG-1"}, domain="RAG"),
        EvalQuery("a1", "agent interleaves reasoning with tool actions", relevant_paper_ids={"P-AG-1"}, domain="Agentic AI"),
        EvalQuery("u1", "unlabelled query"),
    ]
    report = evaluate(retriever, queries, ks=[1, 5, 10])
    assert report["overall"]["n_queries"] == 2
    assert report["skipped_unlabelled"] == ["u1"]
    assert report["overall"]["mrr"] == 1.0
    assert set(report["by_domain"]) == {"RAG", "Agentic AI"}
    report_f = evaluate(retriever, queries, ks=[5], domain_filter=True)
    assert report_f["overall"]["recall@5"] == 1.0


def test_smoke_eval_set(cfg):
    chunks, _ = load_chunks(cfg)
    for c in chunks:
        c.text = c.text + " " + c.text + " " + c.text + " " + c.text  # make them > 300 chars
    rows = make_smoke_eval_set(chunks, n_known_item=5)
    assert sum(r["type"] == "title" for r in rows) == 3
    assert any(r["type"] == "known_item" for r in rows)


def test_cli_full_pipeline(cfg, tmp_path, capsys):
    common = ["--chunks", str(cfg.chunks_path), "--chroma-dir", str(cfg.persist_dir),
              "--collection", "cli_test", "--model", "hashing:256", "--no-strict"]
    assert cli_main(["validate", *common]) == 0
    assert cli_main(["index", *common]) == 0
    capsys.readouterr()
    assert cli_main(["search", *common, "retrieval reduces hallucination", "-k", "2", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["results"]) == 2 and out["results"][0]["paper_id"] == "P-RAG-1"
    eval_path = tmp_path / "gold.jsonl"
    eval_path.write_text(json.dumps({"query_id": "q1", "query": "power law model size compute",
                                     "relevant_paper_ids": ["P-LLM-1"], "domain": "LLM"}))
    assert cli_main(["evaluate", *common, "--eval-set", str(eval_path), "--out", str(tmp_path / "res")]) == 0
    assert (tmp_path / "res" / "summary.json").exists()
    assert len(load_eval_set(eval_path)) == 1


def test_label_sheet_roundtrip(cfg, tmp_path):
    import csv

    common = ["--chunks", str(cfg.chunks_path), "--chroma-dir", str(cfg.persist_dir),
              "--collection", "lbl", "--model", "hashing:256", "--no-strict"]
    assert cli_main(["index", *common]) == 0
    gold = tmp_path / "gold.jsonl"
    gold.write_text(json.dumps({"query_id": "g1", "query": "ReAct agent tool actions", "domain": "Agentic AI"}) + "\n")
    sheet = tmp_path / "sheet.csv"
    assert cli_main(["label-sheet", *common, "--eval-set", str(gold), "-k", "3", "--out", str(sheet)]) == 0
    rows = list(csv.DictReader(sheet.open()))
    assert rows and rows[0]["chunk_id"]
    rows[0]["relevant"] = "1"
    with sheet.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    assert cli_main(["apply-labels", *common, "--sheet", str(sheet), "--eval-set", str(gold)]) == 0
    q = load_eval_set(gold)[0]
    assert q.relevant_chunk_ids == {rows[0]["chunk_id"]} and q.relevant_paper_ids == {rows[0]["paper_id"]}


def test_cli_ask_and_graph_evaluate(cfg, tmp_path, capsys):
    common = ["--chunks", str(cfg.chunks_path), "--chroma-dir", str(cfg.persist_dir),
              "--collection", "ask_test", "--model", "hashing:256", "--no-strict"]
    assert cli_main(["index", *common]) == 0
    capsys.readouterr()
    assert cli_main(["ask", *common, "dense passage retriever wikipedia index", "-k", "3", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["retrieved_passages"]) == 3 and "retrieval_grade" in out
    gold = tmp_path / "g.jsonl"
    gold.write_text(json.dumps({"query_id": "q", "query": "power law model size compute",
                                "relevant_paper_ids": ["P-LLM-1"], "domain": "LLM"}))
    assert cli_main(["evaluate", *common, "--graph", "--eval-set", str(gold), "--out", str(tmp_path / "r")]) == 0
