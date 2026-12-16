"""Retrieval evaluation: Recall@k, Precision@k, Hit@k and MRR.

Eval set format (JSONL, one query per line):

    {"query_id": "rag-01",
     "query": "How does Self-RAG decide when to retrieve?",
     "domain": "RAG",                           # optional, used for per-domain breakdown
     "relevant_chunk_ids": ["2310.11511::chunk_0007"],   # chunk-level labels, and/or
     "relevant_paper_ids": ["2310.11511"]}               # paper-level labels

Relevance level
  * ``chunk``: a hit is a retrieved chunk_id in relevant_chunk_ids.
  * ``paper``: a hit is a retrieved chunk whose paper_id is in relevant_paper_ids.
    Recall counts *distinct* relevant papers found in the top k.
  * ``auto`` (default): chunk labels if a query has them, otherwise paper labels.

Metric definitions (per query, then macro-averaged):
  Recall@k    = |relevant items found in top k| / |relevant items|
  Precision@k = |top-k results that are relevant| / k
  Hit@k       = 1 if any of the top k is relevant
  MRR         = 1 / rank of the first relevant result (0 if none within the depth)
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

from .schema import Chunk, RetrievedPassage

log = logging.getLogger(__name__)


@dataclass
class EvalQuery:
    query_id: str
    query: str
    relevant_chunk_ids: set[str] = field(default_factory=set)
    relevant_paper_ids: set[str] = field(default_factory=set)
    domain: str | None = None

    @property
    def labelled(self) -> bool:
        return bool(self.relevant_chunk_ids or self.relevant_paper_ids)


def load_eval_set(path: str | Path) -> list[EvalQuery]:
    out: list[EvalQuery] = []
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            r = json.loads(line)
            out.append(EvalQuery(
                query_id=str(r.get("query_id") or f"q{n:03d}"),
                query=r["query"],
                relevant_chunk_ids={str(x) for x in r.get("relevant_chunk_ids") or []},
                relevant_paper_ids={str(x) for x in r.get("relevant_paper_ids") or []},
                domain=r.get("domain"),
            ))
    return out


# --------------------------------------------------------------------------- metrics
def _judgements(q: EvalQuery, results: Sequence[RetrievedPassage], level: str) -> tuple[list[bool], list[str], set[str]]:
    """Return (is_relevant per rank, item key per rank, relevant item set)."""
    use_chunks = level == "chunk" or (level == "auto" and q.relevant_chunk_ids)
    if use_chunks:
        keys = [r.chunk_id for r in results]
        return [k in q.relevant_chunk_ids for k in keys], keys, q.relevant_chunk_ids
    keys = [r.paper_id for r in results]
    return [k in q.relevant_paper_ids for k in keys], keys, q.relevant_paper_ids


def recall_at_k(rel: Sequence[bool], keys: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    found = {key for key, r in zip(keys[:k], rel[:k]) if r}
    return len(found) / len(relevant)


def precision_at_k(rel: Sequence[bool], k: int) -> float:
    return sum(rel[:k]) / k


def hit_at_k(rel: Sequence[bool], k: int) -> float:
    return 1.0 if any(rel[:k]) else 0.0


def reciprocal_rank(rel: Sequence[bool]) -> float:
    for i, r in enumerate(rel, 1):
        if r:
            return 1.0 / i
    return 0.0


def score_query(q: EvalQuery, results: Sequence[RetrievedPassage], ks: Sequence[int], level: str = "auto") -> dict[str, Any]:
    rel, keys, relevant = _judgements(q, results, level)
    row: dict[str, Any] = {
        "query_id": q.query_id, "query": q.query, "domain": q.domain,
        "level": "chunk" if (level == "chunk" or (level == "auto" and q.relevant_chunk_ids)) else "paper",
        "n_relevant": len(relevant),
        "first_relevant_rank": next((i for i, r in enumerate(rel, 1) if r), None),
        "mrr": reciprocal_rank(rel),
        "retrieved": [{"rank": p.rank, "chunk_id": p.chunk_id, "paper_id": p.paper_id,
                       "score": round(p.score, 4), "relevant": r} for p, r in zip(results, rel)],
    }
    for k in ks:
        row[f"recall@{k}"] = recall_at_k(rel, keys, relevant, k)
        row[f"precision@{k}"] = precision_at_k(rel, k)
        row[f"hit@{k}"] = hit_at_k(rel, k)
    return row


def _aggregate(rows: list[dict[str, Any]], ks: Sequence[int]) -> dict[str, float]:
    if not rows:
        return {}
    agg = {"n_queries": len(rows), "mrr": mean(r["mrr"] for r in rows)}
    for k in ks:
        for m in ("recall", "precision", "hit"):
            agg[f"{m}@{k}"] = mean(r[f"{m}@{k}"] for r in rows)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in agg.items()}


def evaluate(
    retriever,
    queries: Sequence[EvalQuery],
    ks: Sequence[int] = (1, 3, 5, 10),
    level: str = "auto",
    domain_filter: bool = False,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run every labelled query through the retriever and compute metrics.

    MRR is computed over the full retrieval depth (= max(ks)), i.e. MRR@max(ks).
    If ``domain_filter`` is True, each query is restricted to its own domain.
    """
    ks = sorted(set(ks))
    depth = max(ks)
    labelled = [q for q in queries if q.labelled]
    skipped = [q.query_id for q in queries if not q.labelled]
    if skipped:
        log.warning("Skipping %d unlabelled queries: %s", len(skipped), skipped[:10])
    if not labelled:
        raise ValueError("No labelled queries in eval set")

    rows: list[dict[str, Any]] = []
    if domain_filter:
        for q in labelled:
            res = retriever.search(q.query, top_k=depth, domain=q.domain) if q.domain else retriever.search(q.query, top_k=depth)
            rows.append(score_query(q, res, ks, level))
    else:
        for start in range(0, len(labelled), batch_size):
            batch = labelled[start:start + batch_size]
            for q, res in zip(batch, retriever.search_batch([q.query for q in batch], top_k=depth)):
                rows.append(score_query(q, res, ks, level))

    by_domain: dict[str, list] = defaultdict(list)
    for r in rows:
        by_domain[r["domain"] or "<none>"].append(r)

    return {
        "config": {"ks": ks, "depth": depth, "level": level, "domain_filter": domain_filter,
                   "embedding_model": getattr(retriever.embedder, "model_name", None)},
        "overall": _aggregate(rows, ks),
        "by_domain": {d: _aggregate(rs, ks) for d, rs in sorted(by_domain.items())},
        "skipped_unlabelled": skipped,
        "per_query": rows,
    }


def format_report(report: dict[str, Any], headline_k: int = 5) -> str:
    o = report["overall"]
    k = headline_k if f"recall@{headline_k}" in o else report["config"]["ks"][-1]
    lines = [
        f"Retrieval evaluation  model={report['config']['embedding_model']}  "
        f"level={report['config']['level']}  queries={o['n_queries']}",
        f"  Recall@{k}={o[f'recall@{k}']:.4f}  Precision@{k}={o[f'precision@{k}']:.4f}  "
        f"MRR@{report['config']['depth']}={o['mrr']:.4f}  Hit@{k}={o[f'hit@{k}']:.4f}",
        "",
        f"  {'domain':<12}{'n':>5}{'R@'+str(k):>9}{'P@'+str(k):>9}{'MRR':>9}{'Hit@'+str(k):>9}",
    ]
    for d, a in report["by_domain"].items():
        lines.append(f"  {d:<12}{a['n_queries']:>5}{a[f'recall@{k}']:>9.3f}{a[f'precision@{k}']:>9.3f}"
                     f"{a['mrr']:>9.3f}{a[f'hit@{k}']:>9.3f}")
    lines.append("")
    lines.append("  all cut-offs: " + "  ".join(f"{m}={v}" for m, v in o.items() if "@" in m))
    misses = [r for r in report["per_query"] if r["first_relevant_rank"] is None]
    if misses:
        lines.append(f"\n  {len(misses)} queries with no relevant result in top {report['config']['depth']}:")
        for r in misses[:10]:
            lines.append(f"    - [{r['query_id']}] {r['query'][:90]}")
    return "\n".join(lines)


def save_report(report: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {k: v for k, v in report.items() if k != "per_query"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out / "per_query.jsonl").open("w", encoding="utf-8") as fh:
        for r in report["per_query"]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "report.txt").write_text(format_report(report), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- smoke eval set
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def make_smoke_eval_set(chunks: Sequence[Chunk], n_known_item: int = 150, seed: int = 13) -> list[dict[str, Any]]:
    """Automatically generated *sanity-check* queries — NOT a benchmark.

    * known-item: one sentence copied from a random chunk -> that chunk must come back.
      Checks the index/embedding pipeline is wired correctly (expect Recall@5 > 0.8).
    * title: each paper title as a query -> any chunk of that paper is relevant.

    Report the hand-labelled gold set (eval/gold_queries.jsonl) as the real result.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    candidates = [c for c in chunks if len(c.text) > 300]
    for c in rng.sample(candidates, min(n_known_item, len(candidates))):
        sents = [s for s in _SENT_SPLIT.split(c.text) if 60 <= len(s) <= 300 and not re.search(r"\d{3,}", s)]
        if not sents:
            continue
        rows.append({"query_id": f"ki-{c.chunk_id}", "query": rng.choice(sents), "domain": c.domain,
                     "relevant_chunk_ids": [c.chunk_id], "type": "known_item"})
    seen: set[str] = set()
    for c in chunks:
        if c.paper_id in seen or not c.title:
            continue
        seen.add(c.paper_id)
        rows.append({"query_id": f"title-{c.paper_id}", "query": c.title, "domain": c.domain,
                     "relevant_paper_ids": [c.paper_id], "type": "title"})
    return rows
