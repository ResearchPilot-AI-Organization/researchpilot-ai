import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from researchpilot.retrieval.config import RetrievalConfig  # noqa: E402
from researchpilot.retrieval.embedder import HashingEmbedder  # noqa: E402

PAPERS = {
    "P-LLM-1": ("LLM", "Scaling Laws for Neural Language Models", [
        "Language model loss scales as a power law with model size, dataset size and compute budget.",
        "Larger transformer models are significantly more sample efficient than smaller ones.",
        "We study the optimal allocation of a fixed compute budget across parameters and tokens.",
        "Overfitting depends predictably on the ratio of model parameters to dataset tokens.",
    ]),
    "P-RAG-1": ("RAG", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", [
        "We combine a dense passage retriever with a seq2seq generator for open domain question answering.",
        "The retriever uses maximum inner product search over a Wikipedia vector index.",
        "Retrieval augmentation reduces hallucination by grounding generation in retrieved documents.",
        "RAG models marginalize over the top-k retrieved passages during decoding.",
    ]),
    "P-AG-1": ("Agentic AI", "ReAct: Synergizing Reasoning and Acting in Language Models", [
        "Agents interleave reasoning traces with tool actions such as search and lookup.",
        "The ReAct agent observes environment feedback after each action and updates its plan.",
        "Reasoning traces help the agent track progress and handle exceptions during tool use.",
        "We evaluate the agent on HotpotQA fact verification and interactive decision making in ALFWorld.",
    ]),
}


def make_records():
    rows = []
    for pid, (domain, title, texts) in PAPERS.items():
        for i, t in enumerate(texts):
            rows.append({"chunk_id": f"{pid}::c{i}", "paper_id": pid, "title": title,
                         "text": t, "page_start": i + 1, "page_end": i + 1, "domain": domain,
                         "section": "body", "authors": ["A. Author", "B. Author"]})
    return rows


@pytest.fixture(autouse=True)
def _isolate_project_config(tmp_path, monkeypatch):
    """Tests must not depend on the repo's configs/retrieval.json or RP_* variables."""
    import os

    monkeypatch.setenv("RP_CONFIG", str(tmp_path / "no_project_config.json"))
    for var in [v for v in os.environ if v.startswith("RP_") and v != "RP_CONFIG"]:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def records():
    return make_records()


@pytest.fixture
def chunks_file(tmp_path, records):
    p = tmp_path / "chunks.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return p


@pytest.fixture
def cfg(tmp_path, chunks_file):
    return RetrievalConfig(
        chunks_path=chunks_file, persist_dir=tmp_path / "chroma",
        collection_name="test_chunks", embedding_model="hashing:256",
        expected_chunks=12, expected_papers=3,
    )


@pytest.fixture
def embedder():
    return HashingEmbedder(256)
