"""Final end-to-end checks through the real HTTP API, engine and graphs (scripted model, no downloads).

Covers every orchestration route (research, general, ambiguous with clarification and resume,
out of scope), every reviewer decision (approve, reject, request changes), insufficient evidence,
a withheld unverifiable answer, realistic verifier output, and both model configurations
(base model, and base model + the PEFT adapter selected with RP_LLM_ADAPTER).
"""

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

from researchpilot.intelligence.model_factory import resolve_adapter_path  # noqa: E402
from researchpilot.retrieval.config import RetrievalConfig  # noqa: E402
from researchpilot.ui.runner import Engine  # noqa: E402
from researchpilot.ui.server import create_app  # noqa: E402

PASS = '{"passed": true, "feedback": []}'
FAIL = '{"passed": false, "feedback": ["Explain the mechanism using the evidence."]}'
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"


class Retriever:
    def __init__(self, score=0.9):
        self.score, self.calls = score, []

    def search(self, query, top_k=5, domain=None):
        self.calls.append(query)
        return [{"rank": i, "chunk_id": f"2501.00269v1_p{i}_c1", "paper_id": "2501.00269v1",
                 "title": "Retrieval-augmented generation and hallucination",
                 "text": "Retrieval-augmented generation grounds answers in retrieved documents, which reduces "
                         "but does not eliminate hallucination.",
                 "page_start": i, "page_end": i, "domain": "RAG", "score": self.score, "metadata": {}}
                for i in (1, 2, 3)]


@pytest.fixture(autouse=True)
def _no_adapter_by_default(monkeypatch):
    monkeypatch.delenv("RP_LLM_ADAPTER", raising=False)


def client_for(responses, score=0.9, llm_factory=None, tmp_path=None):
    cfg = RetrievalConfig.from_file(ROOT / "configs/retrieval.json")
    retriever = Retriever(score)
    engine = Engine(lambda _: retriever, llm_factory or (lambda: FakeListChatModel(responses=responses)), cfg,
                    store=tmp_path)
    engine.load()
    assert engine.phase == "ready", engine.error
    return TestClient(create_app(engine, ROOT)), engine


def wait(engine, run_id, *states):
    for _ in range(400):
        run = engine.runs[run_id]
        if run.status in states:
            return run
        time.sleep(0.02)
    raise AssertionError(f"run stayed {run.status}: {run.events[-1]}")


def ask(client, engine, question, pipeline="verified"):
    r = client.post("/api/runs", json={"question": question, "pipeline": pipeline})
    assert r.status_code == 201, r.text
    return wait(engine, r.json()["id"], "paused", "done", "error")


def resume(client, engine, run, **body):
    r = client.post(f"/api/runs/{run.id}/resume", json=body)
    assert r.status_code == 200, r.text
    for _ in range(400):                       # wait for the resumed work to settle
        if run.status in ("paused", "done", "error") and any(e["type"] == "resumed" for e in run.events):
            if run.status != "running":
                return run
        time.sleep(0.02)
    return run


def main_nodes(run):
    return [e["node"] for e in run.events if e["type"] == "node" and e["phase"] == "end" and not e["nested"]]


def final(run):
    return run.events[-1]


# ----------------------------------------------------------------- 1. routes
def test_research_route_reaches_review_with_cited_evidence():
    client, engine = client_for(["RAG reduces but does not eliminate hallucination [1].", PASS])
    run = ask(client, engine, "Does RAG reduce hallucinations?")
    assert run.status == "paused" and run.pause["kind"] == "review"
    assert main_nodes(run)[:2] == ["route_query", "retrieve"] and "verify_answer" in main_nodes(run)
    assert engine.retriever.calls and run.pause["response"]["answer"].endswith("[1].")


def test_general_route_answers_without_search():
    client, engine = client_for(["must not be used"])
    run = ask(client, engine, "hello")
    assert run.status == "done" and run.outcome == "direct" and final(run)["route"] == "general"
    assert engine.retriever.calls == []


def test_general_route_via_llm_router():
    router = '{"route": "general", "reason": "general knowledge"}'
    client, engine = client_for([router, "Lima is the capital of Peru."])
    run = ask(client, engine, "What is the capital of Peru?")
    assert run.outcome == "direct" and final(run)["route"] == "general" and engine.retriever.calls == []


def test_out_of_scope_route_declines_without_search_or_model():
    client, engine = client_for(["must not be used"])
    run = ask(client, engine, "What's the weather in Cairo tomorrow?")
    assert run.outcome == "direct" and final(run)["route"] == "out_of_scope" and engine.retriever.calls == []


def test_ambiguous_route_pauses_for_clarification_and_resumes_into_research():
    client, engine = client_for(["Self-RAG uses reflection tokens [1].", PASS])
    run = ask(client, engine, "how does it work?")
    assert run.status == "paused" and run.pause["kind"] == "clarification"
    assert engine.retriever.calls == []
    assert client.post(f"/api/runs/{run.id}/resume", json={"reply": " "}).status_code == 422
    run = resume(client, engine, run, reply="How does Self-RAG decide when to retrieve?")
    assert run.status == "paused" and run.pause["kind"] == "review"
    assert engine.retriever.calls[0] == "How does Self-RAG decide when to retrieve?"
    nodes = main_nodes(run)
    assert nodes[0] == "route_query" and "clarify" in nodes
    assert nodes.index("retrieve") > nodes.index("clarify") > 0
    assert nodes.count("route_query") == 2                     # routed again after the clarification


# ----------------------------------------------------------------- 2. reviewer decisions
def test_approve_releases_the_verified_answer():
    client, engine = client_for(["RAG reduces hallucination [1].", PASS])
    run = ask(client, engine, "Does RAG reduce hallucinations?")
    run = resume(client, engine, run, action="approve")
    assert run.outcome == "approved" and final(run)["response"]["answer"] == "RAG reduces hallucination [1]."


def test_reject_releases_nothing():
    client, engine = client_for(["RAG reduces hallucination [1].", PASS])
    run = ask(client, engine, "Does RAG reduce hallucinations?")
    run = resume(client, engine, run, action="reject", feedback="Wrong emphasis.")
    assert run.outcome == "rejected" and "response" not in final(run)


def test_requested_changes_are_revised_reverified_then_approved():
    client, engine = client_for(["RAG reduces hallucination [1].", PASS,
                                 "RAG reduces, but does not eliminate, hallucination [1][2].", PASS])
    run = ask(client, engine, "Does RAG reduce hallucinations?")
    run = resume(client, engine, run, action="request_changes", feedback="Say it does not eliminate it.")
    assert run.status == "paused" and run.pause["human_revisions"] == 1
    assert "does not eliminate" in run.pause["response"]["answer"]
    run = resume(client, engine, run, action="approve")
    assert run.outcome == "approved" and "does not eliminate" in final(run)["response"]["answer"]


# ----------------------------------------------------------------- 3. safe failures
def test_insufficient_evidence_never_calls_the_model():
    client, engine = client_for(["must not be used"], score=0.1)
    run = ask(client, engine, "How does quantum annealing schedule qubits in retrieval?")
    assert run.outcome == "no_evidence" and len(engine.retriever.calls) == 3   # first search + 2 rewrites


def test_unverifiable_answer_is_withheld_not_forced():
    client, engine = client_for(["Draft [1].", FAIL, "Second [1].", FAIL, "Third [1].", FAIL])
    run = ask(client, engine, "Does RAG reduce hallucinations?")
    assert run.outcome == "withheld" and "response" not in final(run)


def test_verifier_reply_wrapped_in_prose_is_read_correctly():
    """Qwen often adds a sentence around the JSON; that used to withhold a supported answer."""
    client, engine = client_for(["RAG reduces hallucination [1].", "Here is my evaluation:\n" + PASS])
    run = ask(client, engine, "Does RAG reduce hallucinations?")
    assert run.status == "paused" and run.pause["kind"] == "review"


# ----------------------------------------------------------------- 4. comparison pipelines
@pytest.mark.parametrize("pipeline", ["traditional", "agentic"])
def test_comparison_pipelines_answer_without_verification(pipeline):
    client, engine = client_for(["RAG reduces hallucination [1]."])
    run = ask(client, engine, "Does RAG reduce hallucinations?", pipeline=pipeline)
    assert run.outcome == "answered" and final(run)["response"]["citations"]


# ----------------------------------------------------------------- 5. both model configurations
def _adapter_dir(tmp_path):
    folder = tmp_path / "adapters" / "qwen2.5-3b-researchpilot"
    folder.mkdir(parents=True)
    real = Path("/tmp/real_adapter_config.json")
    config = json.loads(real.read_text()) if real.exists() else {"base_model_name_or_path": BASE_MODEL,
                                                                    "peft_type": "LORA", "r": 16}
    (folder / "adapter_config.json").write_text(json.dumps(config))
    (folder / "adapter_model.safetensors").touch()
    return folder


@pytest.mark.parametrize("config", ["base", "adapter"])
def test_both_model_configurations_run_the_full_workflow(config, tmp_path, monkeypatch):
    selected = []
    if config == "adapter":
        folder = _adapter_dir(tmp_path)
        monkeypatch.setenv("RP_LLM_ADAPTER", str(folder).replace("/", "\\") + "\\")   # Windows-style path

    def factory():
        # what build_chat_model("huggingface") does before loading weights: validate the adapter
        selected.append(resolve_adapter_path(BASE_MODEL, str(folder) if config == "adapter" else None))
        return FakeListChatModel(responses=["RAG reduces hallucination [1].", PASS])

    client, engine = client_for(None, llm_factory=factory)
    status = client.get("/api/status").json()
    assert status["adapter"] == ("qwen2.5-3b-researchpilot" if config == "adapter" else None)
    assert (selected[0] is not None) == (config == "adapter")
    run = ask(client, engine, "Does RAG reduce hallucinations?")
    run = resume(client, engine, run, action="approve")
    assert run.outcome == "approved"


def test_adapter_for_a_different_base_model_is_refused(tmp_path):
    folder = _adapter_dir(tmp_path)
    with pytest.raises(ValueError):
        resolve_adapter_path("meta-llama/Llama-3.2-3B-Instruct", str(folder))
