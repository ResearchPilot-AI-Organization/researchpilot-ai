"""PEFT dataset builder (Member 1): cleaning, filtering, sampling, end-to-end build (offline, scripted teacher)."""

import re

import pytest

from researchpilot.peft.build_dataset import (
    accept_answer, build, clean_answer, clean_question, is_reference_chunk, sample_seeds,
)
from researchpilot.peft.data import INSUFFICIENT_TAG, load_jsonl, markers, validate
from researchpilot.retrieval.schema import RetrievedPassage

EV = [{"chunk_id": f"c{i}", "paper_id": "2311.14648v3", "title": "Calibrated Language Models Must Hallucinate",
       "text": "t", "page_start": i, "page_end": i} for i in range(1, 4)]


# ------------------------------------------------------------------ cleaning (defects seen in the Qwen run)
def test_clean_answer_fixes_qwen_defects():
    raw = ("[1][2] Calibrated Language Models Must Hallucinate (2311.14648v3, p. 1, chunk 2311.14648v3_p1_c1) "
           "Calibrated models must hallucinate at a minimum rate [1]. Calibrated models must hallucinate at a "
           "minimum rate [1].\n\nThis holds for arbitrary facts [2]. This holds for arbitrary facts [2]. The bound")
    out = clean_answer(raw, EV)
    assert not out.startswith("[") and "2311.14648v3, p." not in out
    assert out.count("minimum rate") == 1 and out.count("arbitrary facts") == 1
    assert out.endswith(".") and "The bound" not in out


@pytest.mark.parametrize("answer,reason", [
    ("", "empty"),
    (f"{INSUFFICIENT_TAG} nothing here [1].", "teacher_abstained_on_answerable"),
    ("A claim with no citation at all, long enough to be counted as a real answer here.", "no_citations"),
    ("A long enough answer that cites a passage that does not exist in the evidence [9].", "invalid_marker"),
    ("A long enough answer that cites only the second passage and not the seed one [2].", "seed_not_cited"),
    ("Short [1].", "too_short"),
])
def test_accept_answer_rejections(answer, reason):
    assert accept_answer(answer, 3, seed_marker=1) == reason


def test_accept_good_answer_and_question_cleaning():
    assert accept_answer("Calibration implies a statistical lower bound on the hallucination rate for arbitrary facts that are not determined by the training data [1][3].", 3, 1) is None
    assert clean_question('Question: "Why must calibrated language models hallucinate?"') == \
        "Why must calibrated language models hallucinate?"
    assert clean_question("What does the passage say about calibration?") is None
    assert clean_question("Too short?") is None
    assert clean_question("No question mark here at all in this line") is None


def test_reference_chunks_are_skipped():
    refs = "Smith et al. 2020. In Proceedings of ACL. arXiv preprint. Jones et al. Conference on NLP."
    assert is_reference_chunk(refs) and not is_reference_chunk("We propose a method for retrieval.")


# ------------------------------------------------------------------ builder end to end
def chunk_list(chunks_fixture):
    return chunks_fixture


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k=5, domain=None, **_):
        words = set(re.findall(r"\w+", query.lower()))
        pool = [c for c in self.chunks if domain is None or c.domain == domain]
        pool.sort(key=lambda c: -len(words & set(re.findall(r"\w+", c.text.lower()))))
        return [RetrievedPassage(i + 1, c.chunk_id, c.paper_id, c.title, c.text, c.page_start, c.page_end,
                                 c.domain, 0.8, 0.2) for i, c in enumerate(pool[:top_k])]


class ScriptedTeacher:
    """Writes a question for question prompts and a defect-laden but correct answer for QA prompts."""
    model_name = "scripted-teacher"

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        user = messages[-1][1]
        if "Write ONE specific question" in user:
            topic = re.search(r"studies (\w+)", user).group(1)
            return type("R", (), {"content": f"How does the {topic} method improve results on benchmarks number {self.calls}?"})()
        n = len(re.findall(r"^\[\d+\]", user, re.M))
        cites = "".join(f"[{i}]" for i in range(1, n + 1))
        body = f"The method improves benchmark results through a dedicated approach {cites}."
        return type("R", (), {"content": f"[1][2] {body} {body} It is effective across many tasks {cites}."})()


def _chunks():
    from researchpilot.retrieval.schema import Chunk
    out = []
    domains = ["LLM", "RAG", "Agentic AI"]
    for p in range(9):
        t = ["retrieval", "agents", "scaling"][p % 3] + str(p)
        for i in range(4):
            text = (f"This paper studies {t} for language models in detail. We propose a method based on {t} that "
                    f"improves results on benchmarks. Experiments show the {t} approach is effective. ") * 3
            out.append(Chunk(f"P{p}_p{i + 1}_c1", f"P{p}", f"A study of {t}", text, i + 1, i + 1, domains[p % 3]))
    return out


def test_build_dataset_end_to_end_and_resume(tmp_path):
    chunks = _chunks()
    out = tmp_path / "dataset.jsonl"
    teacher = ScriptedTeacher()
    stats = build(chunks, FakeRetriever(chunks), teacher, n=20, out=out, k=4, abstain_share=0.25, seed=3,
                  eval_questions=["How does Self-RAG decide when to retrieve?"], exclude_chunk_ids={"P0_p1_c1"},
                  teacher="scripted-teacher")
    rows = load_jsonl(out)
    assert stats["seeds"] == 20 and len(rows) == stats.get("kept:answerable", 0) + stats.get("kept:abstain", 0)
    assert stats.get("kept:answerable", 0) > 0 and stats.get("kept:abstain", 0) > 0
    assert all(r["seed_chunk_id"] != "P0_p1_c1" for r in rows)                    # eval chunks excluded
    rep = validate(rows, ["How does Self-RAG decide when to retrieve?"])
    assert rep.ok, rep.summary()
    for r in rows:
        if r["kind"] == "answerable":
            assert not r["answer"].startswith("[") and r["answer"].count("dedicated approach") == 1
            assert r["seed_marker"] in markers(r["answer"])
            assert r["evidence"][r["seed_marker"] - 1]["chunk_id"] == r["seed_chunk_id"]
        else:
            assert r["answer"].startswith(INSUFFICIENT_TAG)
            assert all(p["paper_id"] != r["seed_paper_id"] for p in r["evidence"])
    # resume: nothing new to do for the same n
    again = build(chunks, FakeRetriever(chunks), ScriptedTeacher(), n=20, out=out, k=4, seed=3)
    assert again["already_present"] == 20 or again.get("seeds", 0) <= 20 - len(rows)
    assert len({r["id"] for r in load_jsonl(out)}) == len(load_jsonl(out))


def test_sample_seeds_balanced_and_filtered():
    chunks = _chunks()
    seeds = sample_seeds(chunks, 9, exclude_ids={"P1_p1_c1"}, max_per_paper=2, seed=0)
    assert len({c.paper_id for c in seeds}) == 9 and "P1_p1_c1" not in {c.chunk_id for c in seeds}
