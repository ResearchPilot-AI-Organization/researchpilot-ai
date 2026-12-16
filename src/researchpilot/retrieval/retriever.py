"""Semantic similarity search over the ResearchPilot corpus."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from .config import RetrievalConfig
from .embedder import build_embedder
from .schema import RetrievedPassage, canonical_domain
from .vector_store import ChromaVectorStore


def build_where(domain: str | Sequence[str] | None = None,
                paper_ids: Iterable[str] | None = None) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if domain:
        domains = [domain] if isinstance(domain, str) else list(domain)
        domains = [canonical_domain(d) for d in domains]
        clauses.append({"domain": domains[0]} if len(domains) == 1 else {"domain": {"$in": domains}})
    if paper_ids:
        ids = [str(p) for p in paper_ids]
        clauses.append({"paper_id": ids[0]} if len(ids) == 1 else {"paper_id": {"$in": ids}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class SemanticRetriever:
    """Top-k semantic search returning passages with full source metadata.

    >>> retriever = SemanticRetriever.from_config(RetrievalConfig.from_env())
    >>> for p in retriever.search("How does self-RAG decide when to retrieve?", top_k=5):
    ...     print(p.rank, round(p.score, 3), p.citation())
    """

    def __init__(self, store: ChromaVectorStore, embedder, default_top_k: int = 5, max_top_k: int = 100):
        self.store = store
        self.embedder = embedder
        self.default_top_k = default_top_k
        self.max_top_k = max_top_k
        self._checked = False

    @classmethod
    def from_config(cls, cfg: RetrievalConfig, embedder=None) -> "SemanticRetriever":
        store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
        if store.count() == 0:
            raise RuntimeError(
                f"Collection '{cfg.collection_name}' in {cfg.persist_dir} is empty. "
                "Build it first: python -m researchpilot.retrieval index"
            )
        return cls(store, embedder or build_embedder(cfg), cfg.default_top_k, cfg.max_top_k)

    # ------------------------------------------------------------------ helpers
    def _resolve_k(self, top_k: int | None) -> int:
        k = self.default_top_k if top_k is None else int(top_k)
        if k < 1:
            raise ValueError("top_k must be >= 1")
        if k > self.max_top_k:
            raise ValueError(f"top_k={k} exceeds max_top_k={self.max_top_k}")
        return min(k, self.store.count())

    def _ensure_compatible(self) -> None:
        if not self._checked:
            self.store.check_compatible(self.embedder.model_name)
            self._checked = True

    @staticmethod
    def _to_passages(res: dict[str, Any], i: int, min_score: float | None) -> list[RetrievedPassage]:
        out: list[RetrievedPassage] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(res["ids"][i], res["documents"][i], res["metadatas"][i], res["distances"][i]), 1
        ):
            score = 1.0 - float(dist)
            if min_score is not None and score < min_score:
                continue
            meta = dict(meta or {})
            out.append(RetrievedPassage(
                rank=rank,
                chunk_id=cid,
                paper_id=str(meta.get("paper_id", "")),
                title=str(meta.get("title", "")),
                text=doc or "",
                page_start=meta.get("page_start"),
                page_end=meta.get("page_end"),
                domain=meta.get("domain") or None,
                score=score,
                distance=float(dist),
                metadata=meta,
            ))
        return out

    # ------------------------------------------------------------------ public API
    def search(
        self,
        query: str,
        top_k: int | None = None,
        *,
        domain: str | Sequence[str] | None = None,
        paper_ids: Iterable[str] | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedPassage]:
        return self.search_batch([query], top_k, domain=domain, paper_ids=paper_ids, min_score=min_score)[0]

    def search_batch(
        self,
        queries: Sequence[str],
        top_k: int | None = None,
        *,
        domain: str | Sequence[str] | None = None,
        paper_ids: Iterable[str] | None = None,
        min_score: float | None = None,
    ) -> list[list[RetrievedPassage]]:
        queries = [q.strip() for q in queries]
        if any(not q for q in queries):
            raise ValueError("queries must be non-empty strings")
        self._ensure_compatible()
        k = self._resolve_k(top_k)
        vecs = self.embedder.embed_queries(queries)
        res = self.store.query(vecs, k, where=build_where(domain, paper_ids))
        return [self._to_passages(res, i, min_score) for i in range(len(queries))]


_RETRIEVER_CACHE: dict[tuple, "SemanticRetriever"] = {}


def get_retriever(cfg: RetrievalConfig | None = None) -> "SemanticRetriever":
    """Process-wide cached retriever (loads the embedding model once). Use this from the API/graph."""
    cfg = cfg or RetrievalConfig.from_env()
    key = (str(cfg.persist_dir), cfg.collection_name, cfg.embedding_model)
    if key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[key] = SemanticRetriever.from_config(cfg)
    return _RETRIEVER_CACHE[key]


def format_results(query: str, passages: Sequence[RetrievedPassage], max_chars: int = 300) -> str:
    lines = [f'Query: "{query}"  ({len(passages)} results)', ""]
    for p in passages:
        snippet = " ".join(p.text.split())
        if len(snippet) > max_chars:
            snippet = snippet[:max_chars].rstrip() + "…"
        lines.append(f"[{p.rank}] score={p.score:.3f}  domain={p.domain}  chunk={p.chunk_id}")
        lines.append(f"    {p.citation()}")
        lines.append(f"    {snippet}")
        lines.append("")
    return "\n".join(lines)
