"""The interface layer: real graphs, scripted model, no downloads."""

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402

from researchpilot.retrieval.config import RetrievalConfig  # noqa: E402
from researchpilot.ui.evaluation import load_evaluation, load_questions  # noqa: E402
from researchpilot.ui.runner import Engine  # noqa: E402
from researchpilot.ui.server import create_app  # noqa: E402

PASS = '{"passed": true, "feedback": []}'
FAIL = '{"passed": false, "feedback": ["Explain the mechanism."]}'


class ScriptedRetriever:
    """Returns one batch of scores per search."""

    def __init__(self, *scores):
        self.scores, self.calls = list(scores), []

    def search(self, query, top_k=5, domain=None):
        score = self.scores[min(len(self.calls), len(self.scores) - 1)]
        self.calls.append(query)
        return [{"rank": i, "chunk_id": f"c{i}", "paper_id": f"p{i}", "title": "RAG and hallucinations",
                 "text": "Retrieval reduces hallucinations.", "page_start": i, "page_end": i,
                 "domain": "RAG", "score": score, "metadata": {}} for i in (1, 2)]


def make(responses, *scores):
    cfg = RetrievalConfig.from_file(ROOT / "configs/retrieval.json")
    retriever = ScriptedRetriever(*(scores or (0.9,)))
    engine = Engine(lambda _: retriever, lambda: FakeListChatModel(responses=responses), cfg)
    engine.load()
    assert engine.phase == "ready", engine.error
    return TestClient(create_app(engine, ROOT)), engine


def wait(engine, run_id, *states):
    for _ in range(300):
        run = engine.runs[run_id]
        if run.status in states:
            return run
        time.sleep(0.02)
    raise AssertionError(f"run stayed {run.status}: {run.events[-1]}")


def ask(client, engine, question="Does RAG stop hallucinations?", pipeline="verified", until=("paused", "done")):
    r = client.post("/api/runs", json={"question": question, "pipeline": pipeline})
    assert r.status_code == 201, r.text
    return wait(engine, r.json()["id"], *until)


def finished(run, nested=None):
    """Nodes that finished. ``nested`` selects the verification graph (True) or the main graph (False)."""
    return [e["node"] for e in run.events if e["type"] == "node" and e["phase"] == "end"
            and (nested is None or e["nested"] == nested)]


def decide(client, run, **body):
    return client.post(f"/api/runs/{run.id}/resume", json=body)


def test_retry_revision_pause_and_approval_use_real_node_events():
    client, engine = make(["No citation here.", "It reduces them [1].", PASS], 0.5, 0.9)
    run = ask(client, engine)
    assert finished(run, nested=False) == ["route_query", "retrieve", "evaluate_retrieval", "rewrite_query", "retrieve",
                                           "evaluate_retrieval", "finalize_retrieval", "generate", "verify_answer",
                                           "human_review"]
    assert finished(run, nested=True) == ["verify", "revise", "verify", "finish"]
    assert run.status == "paused" and run.outcome is None
    assert run.pause["ai_revisions"] == 1 and run.pause["human_revisions"] == 0
    assert not any(e["type"] == "completed" for e in run.events)

    assert decide(client, run, action="approve").status_code == 200
    wait(engine, run.id, "done")
    assert run.outcome == "approved"
    assert run.events[-1]["response"]["answer"] == "It reduces them [1]."


def test_human_changes_are_reverified_and_bounded():
    client, engine = make(["Draft [1].", PASS, "Second [1].", PASS, "Third [2].", PASS])
    run = ask(client, engine)
    assert decide(client, run, action="request_changes", feedback="  ").status_code == 422
    assert run.status == "paused", "empty feedback must not end the run"
    for count in (1, 2):
        assert decide(client, run, action="request_changes", feedback="More detail").status_code == 200
        wait(engine, run.id, "paused")
        assert run.pause["human_revisions"] == count
    assert any(e.get("nested") and e["node"] == "verify" for e in run.events)
    assert decide(client, run, action="request_changes", feedback="Again").status_code == 409
    assert decide(client, run, action="reject", feedback="Not useful").status_code == 200
    wait(engine, run.id, "done")
    assert run.outcome == "rejected" and "response" not in run.events[-1]


def test_unverified_answer_is_withheld():
    client, engine = make(["Draft [1].", FAIL, "Second [1].", FAIL, "Third [1].", FAIL])
    run = ask(client, engine)
    assert run.status == "done" and run.outcome == "withheld"
    assert "response" not in run.events[-1]


def test_no_evidence_never_reaches_the_model():
    client, engine = make(["must not be used"], 0.2)
    run = ask(client, engine)
    assert run.outcome == "no_evidence"
    assert finished(run).count("retrieve") == 3


@pytest.mark.parametrize("pipeline", ["traditional", "agentic"])
def test_comparison_pipelines_skip_verification(pipeline):
    client, engine = make(["Answer [1]."])
    run = ask(client, engine, pipeline=pipeline)
    assert run.outcome == "answered" and not finished(run, nested=True)


def test_event_stream_replays_and_continues():
    client, engine = make(["Answer [1]."])
    run = ask(client, engine, pipeline="agentic")

    def read(headers=None):
        text = client.get(f"/api/runs/{run.id}/events", headers=headers or {}).text
        return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {\"seq")]

    assert [e["seq"] for e in read()] == list(range(len(run.events)))
    assert read({"last-event-id": "3"})[0]["seq"] == 4


def test_model_failure_is_reported():
    client, engine = make(["unused"])
    engine.retriever.search = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index missing"))
    run = ask(client, engine, until=("error",))
    assert run.events[-1]["message"] == "RuntimeError: index missing"
    assert not engine.status()["busy"]


# ----------------------------------------------------------------- routing
def test_greeting_and_out_of_scope_skip_the_search():
    client, engine = make(["must not be used"])
    for question, route in (("hello", "general"), ("best cake recipe", "out_of_scope")):
        run = ask(client, engine, question)
        assert run.outcome == "direct" and run.events[-1]["route"] == route
        assert "retrieve" not in finished(run)


def test_clarification_pauses_and_then_researches():
    client, engine = make(["Answer [1].", PASS])
    run = ask(client, engine, "tell me more")
    assert run.pause["kind"] == "clarification" and "Which topic" in run.pause["question"]
    assert decide(client, run, reply=" ").status_code == 422
    assert decide(client, run, reply="How does Self-RAG decide when to retrieve?").status_code == 200
    for _ in range(300):
        if run.pause and run.pause["kind"] == "review":
            break
        time.sleep(0.02)
    assert engine.retriever.calls[0] == "How does Self-RAG decide when to retrieve?"
    assert finished(run)[:2] == ["route_query", "clarify"]


# ----------------------------------------------------------------- saved runs, map and search
def test_finished_runs_survive_a_restart(tmp_path):
    cfg = RetrievalConfig.from_file(ROOT / "configs/retrieval.json")
    parts = (lambda _: ScriptedRetriever(0.9), lambda: FakeListChatModel(responses=["A [1]."]), cfg)
    engine = Engine(*parts, store=tmp_path)
    engine.load()
    run = engine.start("What is RAG?", "agentic")
    wait(engine, run.id, "done")
    for _ in range(100):
        if (tmp_path / "ui_runs" / f"{run.id}.json").is_file():
            break
        time.sleep(0.02)
    again = Engine(*parts, store=tmp_path)
    assert again.runs[run.id].events == run.events and again.runs[run.id].outcome == "answered"


def test_paper_map_search_and_passages(tmp_path):
    pytest.importorskip("chromadb")
    from researchpilot.retrieval.embedder import HashingEmbedder
    from researchpilot.retrieval.retriever import SemanticRetriever
    from researchpilot.retrieval.schema import Chunk
    from researchpilot.retrieval.vector_store import ChromaVectorStore

    texts = {"p1": "lora low rank adaptation", "p2": "lora adapters low rank", "p3": "agents call tools",
             "p4": "dense retrieval of passages"}
    chunks = [Chunk(chunk_id=f"{p}_p{n}_c1", paper_id=p, title=p, text=t, page_start=n, page_end=n, domain="LLM")
              for p, t in texts.items() for n in (1, 2)]
    store, embedder = ChromaVectorStore(tmp_path / "chroma", "papers"), HashingEmbedder(64)
    store.index_chunks(chunks, embedder, progress=False)
    engine = Engine(lambda _: SemanticRetriever(store, embedder), lambda: FakeListChatModel(responses=["x"]),
                    RetrievalConfig.from_file(ROOT / "configs/retrieval.json"), store=tmp_path)
    engine.load()
    client = TestClient(create_app(engine, ROOT))
    points = client.get("/api/space").json()["points"]
    assert len(points) == 4 and all(p["passages"] == 2 for p in points)
    paper = client.get("/api/papers/p1").json()
    assert [r["page"] for r in paper["passages"]] == [1, 2] and paper["related"][0]["paper_id"] == "p2"
    found = client.get("/api/search", params={"q": "lora low rank"}).json()
    assert found["passages"][0]["paper_id"] in ("p1", "p2") and len(found["position"]) == 3
    assert (tmp_path / "ui_paper_space.npz").is_file()


# ----------------------------------------------------------------- evaluation
def test_headline_numbers_come_from_the_report():
    sets = load_evaluation(ROOT)["sets"]
    assert sets["standard"]["citation_coverage"] == [83.33, 83.33, 100.0]
    assert sets["standard"]["latency_s"] == [8.681, 8.470, 14.004]
    assert sets["hard"]["revisions"] == [0, 0, 14]
    assert sets["hard"]["faithfulness"] == [2.0, 2.0, 1.957]
    assert sets["external"]["relevance"] == [2.0, 2.0, 1.667]


def test_questions_without_local_results(tmp_path):
    assert load_questions(tmp_path, "standard") == {"run": None, "questions": []}


def test_corpus_and_status():
    client, _ = make(["x"])
    assert len(client.get("/api/corpus").json()) == 162
    assert client.get("/api/status").json()["limits"]["search_retries"] == 2


def test_saved_answers_and_fine_tuned_results(tmp_path):
    def write(path, *rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    write(tmp_path / "eval/baseline_questions.json", {"questions": [{"id": "q1"}]})
    runs = tmp_path / "eval/results/pipeline_comparison"
    info = {"questions_file": "eval/baseline_questions.json", "n_questions": 1, "n_errors": 0}
    write(runs / "1/summary.json", info)
    write(runs / "2/summary.json", {**info, "n_errors": 1})      # newer but failed: not used
    response = {"answer": "A [1]", "citations": [{"marker": 1, "title": "T", "pages": "p. 1"}]}
    write(runs / "1/answers.jsonl", {"id": "q1", "question": "Q", "domain": "RAG", "pipeline": "verified_agentic_rag",
                                     "latency_s": 2.0, "response": response,
                                     "trace": {"revision_count": 1, "retrieval_trace": {"retries": 1}}})
    data = load_questions(tmp_path, "standard")
    assert data["run"] == "1"
    assert data["questions"][0]["results"]["verified"]["revisions"] == 1
    assert data["questions"][0]["results"]["verified"]["retries"] == 1

    peft = tmp_path / "eval/results/peft_comparison/1"
    write(peft / "summary.json", {"n_questions": 1, "n_errors": 0})
    write(peft / "answers.jsonl", *[{"pipeline": p, "latency_s": 1.0, "response": response} for p in ("base_qwen", "peft_qwen")])
    assert load_evaluation(tmp_path)["peft"]["peft_qwen"]["citation_coverage"] == 100.0


def test_website_export_uses_recorded_runs_and_short_excerpts(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_site import export

    for name in ("docs", "eval"):
        (tmp_path / name).mkdir()
    (tmp_path / "docs/corpus_manifest.json").write_text((ROOT / "docs/corpus_manifest.json").read_text(encoding="utf-8"))
    folder = tmp_path / "eval/results/ui_runs"
    folder.mkdir(parents=True)
    run = {"id": "r1", "status": "done", "created_at": 1.0}
    events = [{"seq": 0, "response": {"evidence": [{"chunk_id": "c", "text": "word " * 400}]}}]
    (folder / "r1.json").write_text(json.dumps({"run": run, "events": events}))
    (folder / "r2.json").write_text(json.dumps({"run": {**run, "id": "r2", "status": "paused"}, "events": []}))
    out = tmp_path / "site"
    assert export(tmp_path, out) == 1
    saved = json.loads((out / "snapshot/runs/r1.json").read_text(encoding="utf-8"))
    assert len(saved[0]["response"]["evidence"][0]["text"]) <= 302
    assert "RP_SNAPSHOT = true" in (out / "index.html").read_text(encoding="utf-8")


# ----------------------------------------------------------------- model selector
class ScriptedSwitch:
    """Stands in for ModelSwitch: two scripted models, and a record of every switch."""

    adapter_name = "test-adapter"

    def __init__(self, base, adapter, problem=None):
        self.llms, self._problem, self.current, self.used = {"base": base, "adapter": adapter}, problem, "base", []

    def problem(self):
        return self._problem

    def options(self):
        return [{"id": "base", "name": "b", "available": True, "problem": None},
                {"id": "adapter", "name": "a", "available": not self._problem, "problem": self._problem}]

    def use(self, choice):
        self.current = choice
        self.used.append(choice)
        return self.llms[choice]

    def active(self):
        return self.current


def make_switch(base, adapter, problem=None):
    cfg = RetrievalConfig.from_file(ROOT / "configs/retrieval.json")
    switch = ScriptedSwitch(FakeListChatModel(responses=base), FakeListChatModel(responses=adapter), problem)
    engine = Engine(lambda _: ScriptedRetriever(0.9), lambda: switch.llms["base"], cfg, switch_factory=lambda _: switch)
    engine.load()
    return TestClient(create_app(engine, ROOT)), engine, switch


def choose(client, engine, until, **body):
    r = client.post("/api/runs", json={"question": "What is RAG?", **body})
    assert r.status_code == 201, r.text
    return wait(engine, r.json()["id"], *until)


def test_base_model_is_the_default_and_the_choice_is_recorded():
    client, engine, _ = make_switch(["Base [1]."], ["Adapter [1]."])
    for body, answer, model in (({}, "Base [1].", "base"), ({"model": "adapter"}, "Adapter [1].", "adapter")):
        run = choose(client, engine, ("done",), pipeline="agentic", **body)
        assert run.events[-1]["response"]["answer"] == answer
        assert next(e for e in run.events if e["type"] == "model")["active"] == model
        assert run.summary()["model"] == model


def test_a_paused_run_continues_with_its_own_model():
    client, engine, switch = make_switch(["Base draft [1].", PASS, "Base revised [1].", PASS], ["Adapter [1]."])
    paused = choose(client, engine, ("paused",))
    choose(client, engine, ("done",), pipeline="agentic", model="adapter")      # another question in between
    assert switch.active() == "adapter"
    assert decide(client, paused, action="request_changes", feedback="More detail").status_code == 200
    for _ in range(300):
        if paused.pause and paused.pause.get("human_revisions") == 1:
            break
        time.sleep(0.02)
    assert switch.used == ["base", "adapter", "base"]
    assert paused.pause["response"]["answer"] == "Base revised [1]."


def test_unavailable_adapter_is_refused_with_the_reason():
    client, engine, _ = make_switch(["Base [1]."], ["x"], problem="The adapter files are not in adapters/x.")
    r = client.post("/api/runs", json={"question": "What is RAG?", "model": "adapter"})
    assert r.status_code == 409 and "adapters/x" in r.json()["detail"]
    assert not engine.runs
    assert client.post("/api/runs", json={"question": "What is RAG?", "model": "other"}).status_code == 422
