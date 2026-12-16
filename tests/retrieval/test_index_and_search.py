import pytest

from researchpilot.retrieval.embedder import HashingEmbedder, default_prefixes
from researchpilot.retrieval.loader import load_chunks
from researchpilot.retrieval.retriever import SemanticRetriever, build_where
from researchpilot.retrieval.vector_store import ChromaVectorStore, IndexMismatchError


@pytest.fixture
def index(cfg, embedder):
    chunks, report = load_chunks(cfg)
    store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    manifest = store.index_chunks(chunks, embedder, dataset_fingerprint=report.stats["fingerprint"])
    return store, manifest, chunks


def test_index_persists_all_chunks_with_manifest(cfg, index):
    store, manifest, chunks = index
    assert store.count() == len(chunks) == manifest["count"] == 12
    assert manifest["embedding_model"] == "hashing:256" and manifest["embedding_dim"] == 256
    assert manifest["n_papers"] == 3
    # a brand-new client on the same directory sees the same data (persistence)
    reopened = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    assert reopened.count() == 12


def test_search_returns_full_metadata(cfg, index, embedder):
    store, _, _ = index
    r = SemanticRetriever(store, embedder)
    res = r.search("dense passage retriever for open domain question answering", top_k=3)
    assert len(res) == 3
    top = res[0]
    assert top.paper_id == "P-RAG-1"
    assert top.title.startswith("Retrieval-Augmented Generation")
    assert top.page_start == 1 and top.page_end == 1 and top.domain == "RAG"
    assert top.metadata["section"] == "body"
    assert top.metadata["authors"] == "A. Author; B. Author"
    assert [p.rank for p in res] == [1, 2, 3]
    assert res[0].score >= res[1].score >= res[2].score
    assert "P-RAG-1" in top.citation() and "p. 1" in top.citation()
    d = top.to_dict()
    assert {"chunk_id", "paper_id", "title", "pages", "citation", "score", "text"} <= set(d)


@pytest.mark.parametrize("k", [1, 5, 12])
def test_top_k_configurable(index, embedder, k):
    store, _, _ = index
    assert len(SemanticRetriever(store, embedder).search("agent tool actions", top_k=k)) == k


def test_top_k_validation_and_clamp(index, embedder):
    store, _, _ = index
    r = SemanticRetriever(store, embedder, max_top_k=50)
    with pytest.raises(ValueError):
        r.search("x", top_k=0)
    with pytest.raises(ValueError):
        r.search("x", top_k=51)
    assert len(r.search("agent", top_k=40)) == 12     # clamped to collection size
    with pytest.raises(ValueError):
        r.search("   ")


def test_domain_and_paper_filters(index, embedder):
    store, _, _ = index
    r = SemanticRetriever(store, embedder)
    res = r.search("language model", top_k=5, domain="agentic_ai")
    assert res and all(p.domain == "Agentic AI" for p in res)
    res = r.search("language model", top_k=5, paper_ids=["P-LLM-1", "P-RAG-1"])
    assert {p.paper_id for p in res} <= {"P-LLM-1", "P-RAG-1"}
    assert build_where("RAG", ["a", "b"]) == {"$and": [{"domain": "RAG"}, {"paper_id": {"$in": ["a", "b"]}}]}
    assert build_where() is None


def test_min_score_filter(index, embedder):
    store, _, _ = index
    res = SemanticRetriever(store, embedder).search("power law scaling compute", top_k=12, min_score=0.2)
    assert res and all(p.score >= 0.2 for p in res)


def test_resume_skips_existing_and_rebuild_resets(cfg, index, embedder):
    store, _, chunks = index
    m = store.index_chunks(chunks, embedder)
    assert m["newly_indexed"] == 0 and m["count"] == 12
    m = store.index_chunks(chunks[:5], embedder, rebuild=True)
    assert m["count"] == 5 and m["newly_indexed"] == 5


def test_model_mismatch_is_rejected(index):
    store, _, chunks = index
    other = HashingEmbedder(128)
    with pytest.raises(IndexMismatchError):
        store.index_chunks(chunks, other)
    with pytest.raises(IndexMismatchError):
        SemanticRetriever(store, other).search("anything")


def test_from_config_requires_index(cfg):
    with pytest.raises(RuntimeError, match="empty"):
        SemanticRetriever.from_config(cfg)


def test_model_prefixes():
    assert default_prefixes("BAAI/bge-small-en-v1.5")[0].startswith("Represent this sentence")
    assert default_prefixes("intfloat/e5-base-v2") == ("query: ", "passage: ")
    assert default_prefixes("sentence-transformers/all-MiniLM-L6-v2") == ("", "")
