"""Tests for the traditional RAG baseline: prompts, citations, chain and run script.

Uses a fake retriever and fake chat models: no network, dataset or vector store.
"""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR / "src", ROOT_DIR / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from pydantic import Field  # noqa: E402

import run_baseline  # noqa: E402  (scripts/run_baseline.py)
from researchpilot.contracts import ResearchResponse  # noqa: E402
from researchpilot.intelligence.citations import (  # noqa: E402
    extract_markers, resolve_citations, to_evidence,
)
from researchpilot.intelligence.model_factory import build_chat_model  # noqa: E402
from researchpilot.intelligence.prompts import (  # noqa: E402
    INSUFFICIENT_EVIDENCE_TAG, NO_EVIDENCE_ANSWER, format_context, split_insufficient_evidence,
)
from researchpilot.retrieval.baseline import (  # noqa: E402
    REFUSAL_ANSWER, answer_query, build_baseline_chain,
)


# --------------------------------------------------------------------------- fakes
@dataclass
class FakePassage:
    """Same fields as researchpilot.retrieval.RetrievedPassage (Member 2)."""
    rank: int
    chunk_id: str
    paper_id: str
    title: str
    text: str
    page_start: int | None
    page_end: int | None
    domain: str | None
    score: float
    distance: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


PASSAGES = [
    FakePassage(1, "2310.11511v1_p3_c2", "2310.11511v1",
                "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
                "Self-RAG trains the model to emit reflection tokens that decide when to retrieve.",
                3, 3, "RAG", 0.82, metadata={"source_url": "http://arxiv.org/abs/2310.11511v1"}),
    FakePassage(2, "2401.15884v1_p2_c1", "2401.15884v1", "Corrective Retrieval Augmented Generation",
                "A lightweight retrieval evaluator grades retrieved documents as correct, "
                "incorrect or ambiguous.",
                2, 2, "RAG", 0.74, metadata={"source_url": "http://arxiv.org/abs/2401.15884v1"}),
    FakePassage(3, "2210.03629v3_p1_c4", "2210.03629v3",
                "ReAct: Synergizing Reasoning and Acting in Language Models",
                "ReAct interleaves reasoning traces with task-specific actions.",
                1, 2, "Agentic AI", 0.61),
]
EVIDENCE = to_evidence(PASSAGES)


class FakeRetriever:
    def __init__(self, passages=None):
        self.passages = list(PASSAGES if passages is None else passages)
        self.calls = []

    def search(self, query, top_k=None):
        self.calls.append((query, top_k))
        return self.passages[:top_k]


class RecordingChatModel(BaseChatModel):
    """Returns canned answers and records the messages it was sent."""
    responses: list[Any]
    stop_reason: str | None = "end_turn"
    calls: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        content = self.responses[min(len(self.calls), len(self.responses)) - 1]
        message = AIMessage(content=content, response_metadata={"stop_reason": self.stop_reason})
        return ChatResult(generations=[ChatGeneration(message=message)])


# --------------------------------------------------------------------------- evidence + prompt
class TestEvidenceAndPrompt(unittest.TestCase):

    def test_to_evidence_numbers_and_keeps_metadata(self):
        self.assertEqual([e.marker for e in EVIDENCE], [1, 2, 3])
        first = EVIDENCE[0]
        self.assertEqual(first.chunk_id, "2310.11511v1_p3_c2")
        self.assertEqual((first.page_start, first.page_end), (3, 3))
        self.assertEqual(first.source_url, "http://arxiv.org/abs/2310.11511v1")
        self.assertEqual(first.domain, "RAG")
        self.assertEqual(EVIDENCE[2].pages, "pp. 1-2")

    def test_to_evidence_accepts_ingestion_records(self):
        record = {"page_content": "Some text.", "metadata": {
            "paper_id": "X1", "title": "T", "page": 7, "chunk_id": "X1_p7_c1",
            "topic": "LLM", "source_url": "http://arxiv.org/abs/X1"}}
        (e,) = to_evidence([record])
        self.assertEqual((e.page_start, e.page_end, e.domain, e.text), (7, 7, "LLM", "Some text."))
        self.assertEqual(e.source_url, "http://arxiv.org/abs/X1")

    def test_context_lists_numbered_passages_with_sources(self):
        blocks = format_context(EVIDENCE).split("\n\n")
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[1].splitlines()[0],
                         "[2] Corrective Retrieval Augmented Generation "
                         "(2401.15884v1, p. 2, chunk 2401.15884v1_p2_c1)")
        self.assertIn(PASSAGES[1].text, blocks[1])

    def test_split_insufficient_evidence(self):
        self.assertEqual(split_insufficient_evidence(f" {INSUFFICIENT_EVIDENCE_TAG} Only X [1]."),
                         (True, "Only X [1]."))
        self.assertEqual(split_insufficient_evidence("Normal answer [1]."), (False, "Normal answer [1]."))


# --------------------------------------------------------------------------- citations
class TestCitations(unittest.TestCase):

    def test_extract_marker_forms(self):
        self.assertEqual(extract_markers("A [1]. B [2, 3]. C [4][5]."), [1, 2, 3, 4, 5])
        self.assertEqual(extract_markers("Range [2-4] and [6–7]."), [2, 3, 4, 6, 7])
        self.assertEqual(extract_markers("Semicolons [1; 3]"), [1, 3])

    def test_extract_dedupes_in_first_seen_order(self):
        self.assertEqual(extract_markers("[3] then [1] then [3] and [1]"), [3, 1])

    def test_extract_ignores_non_numeric_brackets(self):
        self.assertEqual(extract_markers("see [a], [ ], [x1] and f(x)[i]"), [])

    def test_resolve_maps_marker_to_paper_page_chunk(self):
        citations, invalid = resolve_citations("Claim [2]. Other [1].", EVIDENCE)
        self.assertEqual(invalid, [])
        self.assertEqual([c.marker for c in citations], [2, 1])
        crag = citations[0]
        self.assertEqual((crag.paper_id, crag.chunk_id), ("2401.15884v1", "2401.15884v1_p2_c1"))
        self.assertEqual((crag.page_start, crag.page_end), (2, 2))
        self.assertEqual(crag.source_url, "http://arxiv.org/abs/2401.15884v1")
        self.assertAlmostEqual(crag.score, 0.74)
        self.assertEqual(crag.reference,
                         "[2] Corrective Retrieval Augmented Generation (2401.15884v1), "
                         "p. 2, chunk 2401.15884v1_p2_c1")

    def test_out_of_range_markers_are_invalid_not_mapped(self):
        citations, invalid = resolve_citations("Bad [0], fine [3], bad [9].", EVIDENCE)
        self.assertEqual([c.marker for c in citations], [3])
        self.assertEqual(invalid, [0, 9])

    def test_absurd_range_is_not_expanded(self):
        citations, invalid = resolve_citations("Since [1-2024].", EVIDENCE)
        self.assertEqual([c.marker for c in citations], [1])
        self.assertEqual(invalid, [2024])


# --------------------------------------------------------------------------- chain
class TestBaselineChain(unittest.TestCase):

    def test_end_to_end_with_fake_list_model(self):
        llm = FakeListChatModel(responses=["Self-RAG emits reflection tokens [1]; CRAG grades documents [2]."])
        response = answer_query("How do Self-RAG and CRAG work?", FakeRetriever(), llm, top_k=3)
        self.assertIsInstance(response, ResearchResponse)
        self.assertEqual(response.pipeline, "traditional_rag")
        self.assertTrue(response.grounded)
        self.assertFalse(response.insufficient_evidence)
        self.assertEqual([c.paper_id for c in response.citations], ["2310.11511v1", "2401.15884v1"])
        self.assertEqual(len(response.evidence), 3)

    def test_prompt_sent_to_llm_contains_query_and_numbered_passages(self):
        llm = RecordingChatModel(responses=["Answer [1]."])
        answer_query("When does Self-RAG retrieve?", FakeRetriever(), llm, top_k=2)
        self.assertEqual(len(llm.calls), 1)
        system, human = llm.calls[0]
        self.assertEqual(system.type, "system")
        self.assertIn("only the numbered passages", system.content)
        self.assertIn(INSUFFICIENT_EVIDENCE_TAG, system.content)
        self.assertIn("When does Self-RAG retrieve?", human.content)
        self.assertIn("[1] Self-RAG", human.content)
        self.assertIn("[2] Corrective", human.content)
        self.assertNotIn("[3]", human.content)

    def test_top_k_reaches_retriever(self):
        retriever = FakeRetriever()
        chain = build_baseline_chain(retriever, RecordingChatModel(responses=["x [1]"]), top_k=5)
        chain.invoke({"query": "q", "top_k": 2})
        chain.invoke({"query": "q"})
        self.assertEqual(retriever.calls, [("q", 2), ("q", 5)])

    def test_no_evidence_skips_llm_and_abstains(self):
        llm = RecordingChatModel(responses=["should not be used"])
        response = answer_query("Anything?", FakeRetriever(passages=[]), llm)
        self.assertEqual(llm.calls, [])
        self.assertEqual(response.answer, NO_EVIDENCE_ANSWER)
        self.assertTrue(response.insufficient_evidence)
        self.assertFalse(response.grounded)

    def test_model_reported_insufficient_evidence(self):
        llm = RecordingChatModel(responses=[f"{INSUFFICIENT_EVIDENCE_TAG} The passages only cover CRAG [2]."])
        response = answer_query("What is the capital of France?", FakeRetriever(), llm)
        self.assertTrue(response.insufficient_evidence)
        self.assertFalse(response.grounded)
        self.assertEqual(response.answer, "The passages only cover CRAG [2].")
        self.assertEqual([c.marker for c in response.citations], [2])

    def test_answer_without_citations_is_not_grounded(self):
        response = answer_query("q", FakeRetriever(), RecordingChatModel(responses=["No brackets here."]))
        self.assertFalse(response.grounded)
        self.assertEqual(response.citations, [])

    def test_hallucinated_marker_is_reported(self):
        response = answer_query("q", FakeRetriever(), RecordingChatModel(responses=["Yes [1][7]."]), top_k=3)
        self.assertEqual([c.marker for c in response.citations], [1])
        self.assertEqual(response.invalid_citation_markers, [7])

    def test_thinking_blocks_are_not_part_of_answer(self):
        content = [{"type": "thinking", "thinking": "", "signature": "s"},
                   {"type": "text", "text": "ReAct interleaves steps [3]."}]
        response = answer_query("q", FakeRetriever(), RecordingChatModel(responses=[content]))
        self.assertEqual(response.answer, "ReAct interleaves steps [3].")
        self.assertEqual(response.citations[0].paper_id, "2210.03629v3")

    def test_refusal_is_flagged(self):
        response = answer_query("q", FakeRetriever(), RecordingChatModel(responses=[""], stop_reason="refusal"))
        self.assertEqual(response.answer, REFUSAL_ANSWER)
        self.assertEqual(response.stop_reason, "refusal")
        self.assertFalse(response.grounded)

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            answer_query("   ", FakeRetriever(), RecordingChatModel(responses=["x"]))

    def test_response_serialises_to_json(self):
        response = answer_query("q", FakeRetriever(), RecordingChatModel(responses=["A [1]."]))
        data = json.loads(response.model_dump_json())
        self.assertEqual(data["citations"][0]["chunk_id"], "2310.11511v1_p3_c2")
        self.assertEqual(data["citations"][0]["pages"], "p. 3")
        self.assertTrue(data["grounded"])
        self.assertEqual(data["evidence"][2]["page_end"], 2)


# --------------------------------------------------------------------------- model factory
class TestModelFactory(unittest.TestCase):

    def test_default_is_local_llama(self):
        from researchpilot.intelligence import model_factory

        self.assertEqual(model_factory.DEFAULT_PROVIDER, "huggingface")
        self.assertEqual(model_factory.DEFAULT_MODELS["huggingface"], "meta-llama/Llama-3.2-3B-Instruct")

    @unittest.skipUnless(os.getenv("RP_HF_TEST_MODEL"),
                         "set RP_HF_TEST_MODEL to a small chat model, e.g. HuggingFaceTB/SmolLM2-135M-Instruct")
    def test_huggingface_provider_end_to_end(self):
        model_id = os.environ["RP_HF_TEST_MODEL"]
        llm = build_chat_model("huggingface", model_id, max_tokens=40, device_map="cpu")
        response = answer_query("When does Self-RAG retrieve?", FakeRetriever(), llm, top_k=2)
        self.assertTrue(response.answer)
        self.assertNotIn("Passages:", response.answer)  # the prompt must not be echoed back
        self.assertEqual(response.model, model_id)
        # greedy decoding: the same input gives the same answer
        self.assertEqual(answer_query("When does Self-RAG retrieve?", FakeRetriever(), llm, top_k=2).answer,
                         response.answer)

    def test_fake_provider(self):
        llm = build_chat_model("fake", responses=["hi [1]"])
        self.assertEqual(llm.invoke("x").content, "hi [1]")

    def test_unknown_provider(self):
        with self.assertRaises(ValueError):
            build_chat_model("nope")

    def test_anthropic_defaults_without_temperature(self):
        try:
            import langchain_anthropic  # noqa: F401
        except ImportError:
            self.skipTest("langchain-anthropic not installed")
        llm = build_chat_model("anthropic", api_key="test-key")
        self.assertEqual(llm.model, "claude-opus-5-5")
        self.assertIsNone(llm.temperature)  # Opus 5.5 rejects temperature
        self.assertEqual(build_chat_model("anthropic", effort="low", api_key="k").reasoning_effort, "low")


# --------------------------------------------------------------------------- script
class TestRunBaselineScript(unittest.TestCase):

    def test_bundled_question_set_is_valid(self):
        questions = run_baseline.load_questions(run_baseline.DEFAULT_QUESTIONS)
        ids = [q["id"] for q in questions]
        self.assertGreaterEqual(len(questions), 9)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({q["domain"] for q in questions}, {"LLM", "RAG", "Agentic AI"})

    def test_load_questions_jsonl_and_default_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.jsonl"
            path.write_text('{"question": "a?"}\n\n{"id": "x", "question": "b?"}\n', encoding="utf-8")
            self.assertEqual([q["id"] for q in run_baseline.load_questions(path)], ["q01", "x"])

    def test_main_writes_answers_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            qpath = Path(tmp) / "q.json"
            qpath.write_text(json.dumps([
                {"id": "a", "domain": "RAG", "question": "first?"},
                {"id": "b", "domain": "RAG", "question": "second?"},
                {"id": "c", "domain": "LLM", "question": "third?"},
            ]), encoding="utf-8")
            llm = RecordingChatModel(responses=[
                "Grounded [1][2].", "No citation here.", f"{INSUFFICIENT_EVIDENCE_TAG} Not covered."])
            with redirect_stdout(io.StringIO()):
                code = run_baseline.main(
                    ["--questions", str(qpath), "-k", "2", "--out", tmp, "--run-id", "t1", "--quiet"],
                    retriever=FakeRetriever(), llm=llm)
            run_dir = Path(tmp) / "t1"
            records = [json.loads(line) for line in
                       (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual([r["id"] for r in records], ["a", "b", "c"])
        self.assertEqual(len(records[0]["citations"]), 2)
        self.assertEqual(summary["n_questions"], 3)
        self.assertEqual(summary["grounded_rate"], 0.333)
        self.assertEqual(summary["insufficient_evidence_rate"], 0.333)
        self.assertEqual(summary["uncited_answers"], ["b"])
        self.assertEqual(summary["mean_distinct_papers_cited"], 0.67)

    def test_errors_are_recorded_and_run_continues(self):
        class BrokenRetriever:
            def search(self, query, top_k=None):
                if query == "boom?":
                    raise RuntimeError("index offline")
                return PASSAGES[:top_k]

        with tempfile.TemporaryDirectory() as tmp:
            qpath = Path(tmp) / "q.json"
            qpath.write_text(json.dumps(["boom?", "fine?"]), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                code = run_baseline.main(["--questions", str(qpath), "--out", tmp, "--run-id", "t2",
                                          "--quiet", "--provider", "fake"], retriever=BrokenRetriever())
            summary = json.loads((Path(tmp) / "t2" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertEqual(summary["n_errors"], 1)
        self.assertEqual(summary["n_answered"], 1)


if __name__ == "__main__":
    unittest.main()
