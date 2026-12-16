import json

import pytest

from researchpilot.retrieval.loader import (
    DatasetValidationError, load_chunks, normalize_records, validate_chunks,
)
from researchpilot.retrieval.schema import canonical_domain


def test_load_valid_dataset(cfg):
    chunks, report = load_chunks(cfg)
    assert report.ok, report.summary()
    assert report.stats["n_chunks"] == 12
    assert report.stats["n_papers"] == 3
    assert set(report.stats["domains"]) == {"LLM", "RAG", "Agentic AI"}
    c = chunks[0]
    assert c.paper_id == "P-LLM-1" and c.page_start == 1 and c.title.startswith("Scaling")
    assert c.extra["section"] == "body"


def test_count_mismatch_is_error_when_strict(cfg):
    cfg.expected_chunks = 15_495
    with pytest.raises(DatasetValidationError, match="expected 15495 chunks"):
        load_chunks(cfg)
    cfg.strict = False
    _, report = load_chunks(cfg)
    assert report.ok and any("15495" in w for w in report.warnings)


def test_duplicate_ids_empty_text_and_missing_pages(cfg, records):
    records[1]["chunk_id"] = records[0]["chunk_id"]
    records[2]["text"] = "  "
    records[3]["page_start"] = None
    records[3]["page_end"] = None
    chunks, _ = normalize_records(records)
    report = validate_chunks(chunks, cfg)
    joined = " ".join(report.errors)
    assert "duplicate chunk_id" in joined
    assert "empty 'text'" in joined
    assert "without page metadata" in joined


def test_aliases_nested_metadata_and_page_lists(cfg, tmp_path):
    recs = [{"page_content": "Some passage text about retrieval.",
             "metadata": {"doc_id": "X1", "paper_title": "T", "pages": [4, 5], "category": "rag"}}]
    chunks, fmap = normalize_records(recs)
    c = chunks[0]
    assert (c.paper_id, c.title, c.page_start, c.page_end, c.domain) == ("X1", "T", 4, 5, "RAG")
    assert c.chunk_id == "X1::chunk_0000"   # derived deterministically
    assert fmap["text"] == "page_content"


def test_explicit_field_map(cfg, tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps({"cid": "a", "pid": "p", "name": "T", "body": "text " * 20,
                             "pg": 3, "domain": "LLM"}))
    cfg.chunks_path = p
    cfg.expected_chunks = cfg.expected_papers = None
    cfg.expected_domains = ("LLM",)
    chunks, report = load_chunks(cfg.__class__(**{**cfg.__dict__, "field_map": {
        "chunk_id": "cid", "paper_id": "pid", "title": "name", "text": "body", "page_start": "pg"}}))
    assert report.ok, report.summary()
    assert chunks[0].chunk_id == "a" and chunks[0].page_start == 3


def test_unmappable_columns_give_helpful_error(cfg, tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps({"foo": 1, "bar": 2}))
    cfg.chunks_path = p
    _, report = load_chunks(cfg, raise_on_error=False)
    assert not report.ok and "--field-map" in report.errors[-1]


@pytest.mark.parametrize("raw,expected", [
    ("agentic_ai", "Agentic AI"), ("Agentic-AI", "Agentic AI"), ("rag", "RAG"),
    ("LLMs", "LLM"), ("Large Language Models", "LLM"), ("Vision", "Vision"),
])
def test_canonical_domain(raw, expected):
    assert canonical_domain(raw) == expected


def test_parquet_and_csv(cfg, records, tmp_path):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(records).drop(columns=["authors"])
    for name, writer in (("c.csv", df.to_csv), ("c.parquet", df.to_parquet)):
        path = tmp_path / name
        writer(path, index=False)
        cfg.chunks_path = path
        chunks, report = load_chunks(cfg)
        assert report.ok and len(chunks) == 12 and isinstance(chunks[0].page_start, int)


def test_wrapped_json_with_unknown_key_and_content_page_fields(cfg, records, tmp_path):
    rows = [{"chunk_id": r["chunk_id"], "paper_id": r["paper_id"], "title": r["title"],
             "content": r["text"], "page": r["page_start"], "domain": r["domain"].lower().replace(" ", "_")}
            for r in records]
    p = tmp_path / "retrieval_chunks.json"
    p.write_text(json.dumps({"version": "1.0", "stats": {"n": 12}, "retrieval_chunks": rows}))
    cfg.chunks_path = p
    chunks, report = load_chunks(cfg)
    assert report.ok, report.summary()
    assert report.field_map["text"] == "content" and report.field_map["page_start"] == "page"
    assert {c.domain for c in chunks} == {"LLM", "RAG", "Agentic AI"}
