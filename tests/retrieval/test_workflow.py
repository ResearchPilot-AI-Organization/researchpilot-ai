"""Agentic workflow tests: config finalization, Member 1/3 hooks, insufficient evidence,
response-time instrumentation, experiments, benchmark and report."""

import json
import sys
import textwrap

import pytest

pytest.importorskip("langgraph")

from researchpilot.retrieval.benchmark import benchmark_graph, benchmark_search, latency_stats  # noqa: E402
from researchpilot.retrieval.cli import main as cli_main  # noqa: E402
from researchpilot.retrieval.config import RetrievalConfig, load_callable  # noqa: E402
from researchpilot.retrieval.evaluation import EvalQuery  # noqa: E402
from researchpilot.retrieval.experiments import finalize_config, run_experiments  # noqa: E402
from researchpilot.retrieval.graph import (  # noqa: E402
    INSUFFICIENT_EVIDENCE_ANSWER, NODE_EVALUATE, NODE_FINALIZE, NODE_GENERATE, NODE_RETRIEVE,
    build_agentic_pipeline, build_retrieval_graph, extractive_generator, format_evidence,
    run_retrieval, summarize_timings,
)
from researchpilot.retrieval.loader import load_chunks  # noqa: E402
from researchpilot.retrieval.report import build_report  # noqa: E402
from researchpilot.retrieval.retriever import SemanticRetriever  # noqa: E402
from researchpilot.retrieval.schema import RetrievedPassage  # noqa: E402
from researchpilot.retrieval.vector_store import ChromaVectorStore  # noqa: E402

Q = "How does retrieval augmented generation reduce hallucination?"
GOOD = "retrieval augmented generation reduces hallucination by grounding"


def P(cid, score, rank, text="unrelated text", title="Paper"):
    return RetrievedPassage(rank, cid, "P1", title, text, 3, 4, "RAG", score, 1 - score)


class FakeRetriever:
    def __init__(self, good=False):
        self.good = good
        self.embedder = type("E", (), {"model_name": "fake"})()

    def search(self, query, top_k=5, domain=None, **_):
        if self.good:
            return [P(f"g{i}", 0.9 - i * 0.01, i + 1, GOOD, "RAG paper") for i in range(top_k)]
        return [P(f"{query[:8]}{i}", 0.2, i + 1) for i in range(top_k)]

    def search_batch(self, queries, top_k=5, **kw):
        return [self.search(q, top_k, **kw) for q in queries]


class SpyGenerator:
    def __init__(self, result=None, raise_exc=None):
        self.calls, self.result, self.raise_exc = [], result, raise_exc

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.raise_exc:
            raise self.raise_exc
        return self.result if self.result is not None else {"answer": "grounded answer [1]", "citations": [1]}


# ------------------------------------------------------------------ config finalization
def test_config_precedence_file_env_override(tmp_path, monkeypatch):
    f = tmp_path / "retrieval.json"
    f.write_text(json.dumps({"embedding_model": "from-file", "default_top_k": 8, "sufficient_score": 0.61,
                             "_selected_variant": "x"}))
    cfg = RetrievalConfig.from_env(config_file=f)
    assert (cfg.embedding_model, cfg.default_top_k, cfg.sufficient_score) == ("from-file", 8, 0.61)
    monkeypatch.setenv("RP_TOP_K", "3")
    cfg = RetrievalConfig.from_env(config_file=f, embedding_model="from-cli")
    assert cfg.default_top_k == 3 and cfg.embedding_model == "from-cli"


def test_config_save_roundtrip(tmp_path):
    cfg = RetrievalConfig(embedding_model="m", sufficient_score=0.66)
    path = cfg.save(tmp_path / "c.json", keys=["embedding_model", "sufficient_score"], note="hi")
    assert json.loads(path.read_text())["_note"] == "hi"
    assert RetrievalConfig.from_file(path).sufficient_score == 0.66


def test_load_callable(tmp_path, monkeypatch):
    (tmp_path / "member1_mod.py").write_text("def transform_query(q, p, f):\n    return 'rewritten ' + q\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    fn = load_callable("member1_mod:transform_query")
    assert fn("x", "y", "z") == "rewritten x"
    assert load_callable(None) is None and load_callable(len) is len
    with pytest.raises(ValueError):
        load_callable("no_colon")


# ------------------------------------------------------------------ Member 1 hook via config
def test_member1_transformer_loaded_from_config_path(tmp_path, monkeypatch):
    (tmp_path / "m1.py").write_text(textwrap.dedent("""
        CALLS = []
        def transform_query(question, previous_query, feedback):
            CALLS.append(previous_query)
            return f"m1 rewrite {len(CALLS)}"
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    cfg = RetrievalConfig(query_transformer="m1:transform_query", max_retries=2)
    out = run_retrieval(build_retrieval_graph(FakeRetriever(), cfg=cfg), Q)
    assert out["query_history"] == [Q, "m1 rewrite 1", "m1 rewrite 2"]
    assert sys.modules["m1"].CALLS == [Q, "m1 rewrite 1"]


# ------------------------------------------------------------------ insufficient evidence
def test_insufficient_evidence_after_max_retries_abstains():
    gen = SpyGenerator()
    graph = build_agentic_pipeline(FakeRetriever(good=False), RetrievalConfig(max_retries=2), generator=gen)
    out = run_retrieval(graph, Q)
    assert out["retry_count"] == 2
    assert out["evidence_status"] == "insufficient" and out["insufficient_evidence"] is True
    assert out["answer"] == INSUFFICIENT_EVIDENCE_ANSWER and out["generation"] == {"abstained": True}
    assert gen.calls == []                                   # generator never called
    assert len(out["retrieved_passages"]) == 5               # best evidence still returned for display


def test_insufficient_evidence_generate_policy_passes_flag():
    gen = SpyGenerator()
    cfg = RetrievalConfig(max_retries=1, insufficient_policy="generate")
    out = run_retrieval(build_agentic_pipeline(FakeRetriever(), cfg, generator=gen), Q)
    assert len(gen.calls) == 1 and gen.calls[0]["insufficient_evidence"] is True
    assert out["answer"] == "grounded answer [1]"


def test_partial_counts_as_usable_evidence():
    class Partial(FakeRetriever):
        def search(self, query, top_k=5, **_):
            return [P(f"p{i}", 0.6, i + 1) for i in range(top_k)]
    out = run_retrieval(build_agentic_pipeline(Partial(), RetrievalConfig(max_retries=1), generator=SpyGenerator()), Q)
    assert out["evidence_status"] == "partial" and out["insufficient_evidence"] is False


def test_best_grade_over_attempts_is_kept():
    class ThenWorse(FakeRetriever):
        n = 0

        def search(self, query, top_k=5, **_):
            ThenWorse.n += 1
            s = 0.6 if ThenWorse.n == 1 else 0.1
            return [P(f"a{ThenWorse.n}{i}", s, i + 1) for i in range(top_k)]
    cfg = RetrievalConfig(max_retries=2, retry_on_partial=True)
    out = run_retrieval(build_retrieval_graph(ThenWorse(), cfg=cfg), Q)
    assert out["grade_history"] == ["partial", "insufficient", "insufficient"]
    assert out["evidence_status"] == "partial"


def test_conditional_rewriting_partial_stops_by_default():
    class Partial(FakeRetriever):
        calls = 0

        def search(self, query, top_k=5, **_):
            Partial.calls += 1
            return [P(f"p{i}", 0.6, i + 1) for i in range(top_k)]
    out = run_retrieval(build_retrieval_graph(Partial(), cfg=RetrievalConfig(max_retries=2)), Q)
    assert Partial.calls == 1 and out["retry_count"] == 0 and out["evidence_status"] == "partial"
    Partial.calls = 0
    out = run_retrieval(build_retrieval_graph(Partial(), cfg=RetrievalConfig(max_retries=2, retry_on_partial=True)), Q)
    assert Partial.calls == 3 and out["retry_count"] == 2


# ------------------------------------------------------------------ Member 3 handoff
def test_evidence_handoff_to_member3_generator():
    gen = SpyGenerator()
    out = run_retrieval(build_agentic_pipeline(FakeRetriever(good=True), RetrievalConfig(), generator=gen), Q, top_k=3)
    call = gen.calls[0]
    assert call["question"] == Q and call["insufficient_evidence"] is False
    assert [p["rank"] for p in call["evidence"]] == [1, 2, 3]
    assert {"citation", "paper_id", "title", "pages", "text", "chunk_id"} <= set(call["evidence"][0])
    assert call["evidence_context"].startswith("[1] RAG paper [P1], pp. 3-4\n")
    assert out["answer"] == "grounded answer [1]" and out["generation"]["citations"] == [1]


def test_generator_returning_string_and_failing_generator():
    out = run_retrieval(build_agentic_pipeline(FakeRetriever(True), generator=SpyGenerator(result="plain")), Q)
    assert out["answer"] == "plain"
    out = run_retrieval(build_agentic_pipeline(FakeRetriever(True), generator=SpyGenerator(raise_exc=RuntimeError("boom"))), Q)
    assert out["answer"] == "" and any("boom" in e for e in out["errors"])


def test_generator_from_config_path_and_extractive_placeholder():
    cfg = RetrievalConfig(generator="researchpilot.retrieval.graph:extractive_generator")
    out = run_retrieval(build_agentic_pipeline(FakeRetriever(True), cfg), Q, top_k=4)
    assert out["answer"].startswith("[1] ") and len(out["generation"]["citations"]) == 3
    assert extractive_generator(Q, [], insufficient_evidence=True)["answer"].startswith("(low-confidence")


def test_format_evidence_truncates_and_numbers():
    ctx = format_evidence([P("a", 0.9, 1, "x " * 2000).to_dict(), P("b", 0.8, 2, "short").to_dict()], max_chars=50)
    assert ctx.split("\n")[0].startswith("[1] ") and "…" in ctx and "[2] " in ctx


# ------------------------------------------------------------------ response times
def test_every_node_is_timed():
    out = run_retrieval(build_agentic_pipeline(FakeRetriever(), RetrievalConfig(max_retries=1), generator=SpyGenerator()), Q)
    nodes = [t["node"] for t in out["timings"]]
    assert nodes.count(NODE_RETRIEVE) == 2 and nodes.count(NODE_EVALUATE) == 2
    assert NODE_FINALIZE in nodes and NODE_GENERATE in nodes
    s = summarize_timings(out)
    assert s["total_ms"] >= 0 and NODE_RETRIEVE in s


def test_latency_stats_and_benchmarks():
    st = latency_stats([10, 20, 30, 40, 100])
    assert st["p50_ms"] == 30 and st["max_ms"] == 100 and st["n"] == 5
    assert latency_stats([]) == {"n": 0}
    b = benchmark_search(FakeRetriever(), ["a", "b", "c"], top_k=3)
    assert b["single_query"]["n"] == 3 and b["batch_throughput_qps"] > 0
    g = benchmark_graph(build_retrieval_graph(FakeRetriever(), cfg=RetrievalConfig(max_retries=1)), ["a", "b"])
    assert g["mean_retries"] == 1 and g["insufficient_evidence_rate"] == 1.0
    assert set(g["per_node_mean_ms"]) >= {NODE_RETRIEVE, NODE_EVALUATE, NODE_FINALIZE}


# ------------------------------------------------------------------ experiments + report (real Chroma, hashing models)
def _gold(tmp_path):
    rows = [{"query_id": "r1", "query": "dense passage retriever wikipedia index", "domain": "RAG",
             "relevant_paper_ids": ["P-RAG-1"]},
            {"query_id": "a1", "query": "agent interleaves reasoning traces with tool actions", "domain": "Agentic AI",
             "relevant_paper_ids": ["P-AG-1"]},
            {"query_id": "l1", "query": "loss scales as a power law with model size", "domain": "LLM",
             "relevant_paper_ids": ["P-LLM-1"]}]
    p = tmp_path / "gold.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def test_experiments_pick_best_and_finalize_config(cfg, tmp_path):
    chunks, _ = load_chunks(cfg)
    gold = [EvalQuery("r1", "dense passage retriever wikipedia index", set(), {"P-RAG-1"}, "RAG"),
            EvalQuery("x", "agent tool actions", set(), {"P-AG-1"}, "Agentic AI")]
    res = run_experiments(cfg, chunks, {"gold": gold}, models=["hashing:64", "hashing:256"], latency_queries=5)
    assert len(res["variants"]) == 4 and res["primary_eval_set"] == "gold"
    assert res["best"] in res["variants"]
    path = finalize_config(cfg, res, tmp_path / "configs" / "retrieval.json")
    loaded = RetrievalConfig.from_env(config_file=path)
    assert loaded.embedding_model == res["best"]["embedding_model"]
    assert loaded.collection_name == res["best"]["collection"]
    assert json.loads(path.read_text())["_selected_variant"] == res["best"]["variant"]


def test_report_generation(cfg, embedder, tmp_path):
    chunks, _ = load_chunks(cfg)
    store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    store.index_chunks(chunks, embedder)
    rep = build_report(cfg, out_dir=tmp_path / "res", gold_path=_gold(tmp_path), n_latency=3,
                       retriever=SemanticRetriever(store, embedder))
    md = (tmp_path / "res" / "RETRIEVAL_REPORT.md").read_text()
    assert rep["primary_eval_set"] == "gold"
    for section in ("Summary", "Final retrieval configuration", "Retrieval effectiveness",
                    "Agentic workflow behaviour", "Response times", "Method and limitations"):
        assert section in md
    assert "agentic loop" in md and (tmp_path / "res" / "report.json").exists()


def test_cli_experiment_benchmark_report_ask(cfg, tmp_path, capsys):
    common = ["--chunks", str(cfg.chunks_path), "--chroma-dir", str(cfg.persist_dir), "--model", "hashing:256",
              "--no-strict"]
    gold = str(_gold(tmp_path))
    conf = tmp_path / "configs" / "retrieval.json"
    assert cli_main(["experiment", *common, "--models", "hashing:128", "hashing:256", "--title", "on",
                     "--eval-set", gold, "--out", str(tmp_path / "exp"), "--config-out", str(conf)]) == 0
    assert conf.exists()
    best = json.loads(conf.read_text())
    run = [*common[:4], "--model", best["embedding_model"], "--collection", best["collection_name"], "--no-strict"]
    assert cli_main(["benchmark", *run, "--eval-set", gold, "-n", "3", "--out", str(tmp_path / "b.json")]) == 0
    assert "end_to_end" in json.loads((tmp_path / "b.json").read_text())["agentic_loop"]
    assert cli_main(["report", *run, "--eval-set", gold, "-n", "3", "--out", str(tmp_path / "rep")]) == 0
    assert (tmp_path / "rep" / "RETRIEVAL_REPORT.md").exists()
    capsys.readouterr()
    assert cli_main(["ask", *run, "dense passage retriever", "--generator",
                     "researchpilot.retrieval.graph:extractive_generator", "--policy", "generate", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["answer"] and "evidence_status" in out and out["timings"]


def test_config_paths_are_portable(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"chunks_path": "data\\processed\\retrieval_chunks.json",
                             "persist_dir": "data\\vector_store\\chroma"}))
    cfg = RetrievalConfig.from_file(f)
    assert cfg.chunks_path.as_posix() == "data/processed/retrieval_chunks.json"
    assert cfg.persist_dir.parts[-1] == "chroma"
    saved = json.loads(cfg.save(tmp_path / "out.json", keys=["chunks_path", "persist_dir"]).read_text())
    assert saved == {"chunks_path": "data/processed/retrieval_chunks.json", "persist_dir": "data/vector_store/chroma"}


def test_report_hard_set_and_member1_comparison(cfg, embedder, tmp_path, monkeypatch):
    import researchpilot.retrieval.report as report_mod

    (tmp_path / "m1_fake.py").write_text("def transform_query(q, p, f):\n    return q + ' retrieval tool agent'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(report_mod, "MEMBER1_TRANSFORMER", "m1_fake:transform_query")
    chunks, _ = load_chunks(cfg)
    store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    store.index_chunks(chunks, embedder)
    hard = tmp_path / "hard.jsonl"
    hard.write_text(json.dumps({"query_id": "hard-r1", "query": "DPR wikipedia", "domain": "RAG",
                                "relevant_paper_ids": ["P-RAG-1"]}))
    rep = report_mod.build_report(cfg, out_dir=tmp_path / "res", gold_path=_gold(tmp_path), n_latency=3,
                                  retriever=SemanticRetriever(store, embedder), hard_path=hard)
    assert set(rep["effectiveness"]) == {"gold", "hard"}
    methods = rep["effectiveness"]["hard"]["methods"]
    assert set(methods) == {"single-shot", "agentic loop (rule-based rewrite)", "agentic loop (Member 1 transform)"}
    assert rep["hard_set_behaviour"]["end_to_end"]["n"] == 1
    md = (tmp_path / "res" / "RETRIEVAL_REPORT.md").read_text()
    assert "On the **hard** set" in md and "Member 1 transform" in md and "LLM-assisted" in md


def test_report_without_member1_module_has_two_methods(cfg, embedder, tmp_path, monkeypatch):
    import researchpilot.retrieval.report as report_mod

    monkeypatch.setattr(report_mod, "MEMBER1_TRANSFORMER", "no_such_module_xyz:transform_query")
    chunks, _ = load_chunks(cfg)
    store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    store.index_chunks(chunks, embedder)
    rep = report_mod.build_report(cfg, out_dir=tmp_path / "r", gold_path=_gold(tmp_path), n_latency=2,
                                  retriever=SemanticRetriever(store, embedder), hard_path=None)
    assert list(rep["effectiveness"]["gold"]["methods"]) == ["single-shot", "agentic loop (rule-based rewrite)"]


def test_report_with_member1_configured_keeps_rule_based_comparison(cfg, embedder, tmp_path, monkeypatch):
    import researchpilot.retrieval.report as report_mod

    (tmp_path / "m1_conf.py").write_text("def transform_query(q, p, f):\n    return q + ' agent'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(report_mod, "MEMBER1_TRANSFORMER", "m1_conf:transform_query")
    cfg.query_transformer = "m1_conf:transform_query"
    chunks, _ = load_chunks(cfg)
    store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    store.index_chunks(chunks, embedder)
    rep = report_mod.build_report(cfg, out_dir=tmp_path / "r", gold_path=_gold(tmp_path), n_latency=2,
                                  retriever=SemanticRetriever(store, embedder), hard_path=None)
    assert list(rep["effectiveness"]["gold"]["methods"]) == [
        "single-shot", "agentic loop (Member 1 transform)", "agentic loop (rule-based rewrite)"]


def test_missing_configured_transformer_falls_back_to_rule_based(caplog):
    cfg = RetrievalConfig(query_transformer="no_such_pkg_xyz.mod:transform_query", max_retries=1)
    with caplog.at_level("WARNING"):
        out = run_retrieval(build_retrieval_graph(FakeRetriever(), cfg=cfg), Q)
    assert out["retry_count"] == 1 and len(out["query_history"]) == 2      # loop still works
    assert "unavailable" in caplog.text


def test_project_config_file_is_ignored_by_tests(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "retrieval.json").write_text(json.dumps({"embedding_model": "should-not-load"}))
    assert RetrievalConfig.from_env().embedding_model != "should-not-load"
