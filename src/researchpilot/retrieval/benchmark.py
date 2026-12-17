"""Response-time testing for retrieval and the agentic retrieval workflow."""

from __future__ import annotations

import statistics
import time
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np


def latency_stats(ms: Sequence[float]) -> dict[str, float]:
    if not ms:
        return {"n": 0}
    a = np.asarray(ms, dtype=float)
    return {"n": int(a.size), "mean_ms": round(float(a.mean()), 2), "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2), "p99_ms": round(float(np.percentile(a, 99)), 2),
            "max_ms": round(float(a.max()), 2)}


def benchmark_search(retriever, queries: Sequence[str], top_k: int = 5, warmup: int = 3) -> dict[str, Any]:
    """Single-query latency (embed + vector search) and batched throughput."""
    for q in list(queries)[:warmup]:
        retriever.search(q, top_k=top_k)
    times = []
    for q in queries:
        t0 = time.perf_counter()
        retriever.search(q, top_k=top_k)
        times.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    retriever.search_batch(list(queries), top_k=top_k)
    batch_s = time.perf_counter() - t0
    return {"single_query": latency_stats(times),
            "batch_throughput_qps": round(len(queries) / max(batch_s, 1e-9), 1)}


def benchmark_graph(graph, queries: Sequence[str], top_k: int = 5, warmup: int = 2) -> dict[str, Any]:
    """End-to-end latency of the LangGraph workflow plus retry / evidence statistics."""
    from .graph import initial_state

    for q in list(queries)[:warmup]:
        graph.invoke(initial_state(q, top_k=top_k))
    totals, node_ms = [], defaultdict(list)
    retries, grades, evidence, errors = [], Counter(), Counter(), 0
    for q in queries:
        t0 = time.perf_counter()
        out = graph.invoke(initial_state(q, top_k=top_k))
        totals.append((time.perf_counter() - t0) * 1000)
        per_node = defaultdict(float)
        for t in out.get("timings", []):
            per_node[t["node"]] += t["ms"]
        for node, ms in per_node.items():
            node_ms[node].append(ms)
        retries.append(out.get("retry_count", 0))
        grades[out.get("retrieval_grade", "?")] += 1
        evidence[out.get("evidence_status", "?")] += 1
        errors += len(out.get("errors", []))
    n = len(queries)
    return {
        "end_to_end": latency_stats(totals),
        "per_node_mean_ms": {k: round(statistics.fmean(v), 2) for k, v in node_ms.items()},
        "mean_retries": round(statistics.fmean(retries), 3) if retries else 0.0,
        "retry_distribution": dict(sorted(Counter(retries).items())),
        "accepted_first_attempt_rate": round(sum(r == 0 for r in retries) / n, 3) if n else 0.0,
        "evidence_status": dict(evidence),
        "insufficient_evidence_rate": round(evidence.get("insufficient", 0) / n, 3) if n else 0.0,
        "errors": errors,
    }


def cold_start(cfg) -> tuple[dict[str, float], Any]:
    """Time to load the embedding model + open the index, and the first query."""
    from .retriever import SemanticRetriever

    t0 = time.perf_counter()
    retriever = SemanticRetriever.from_config(cfg)
    _ = retriever.embedder.embed_query("warm up")
    load_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    retriever.search("What is retrieval-augmented generation?", top_k=cfg.default_top_k)
    first_ms = (time.perf_counter() - t0) * 1000
    return {"model_and_index_load_ms": round(load_ms, 1), "first_query_ms": round(first_ms, 1)}, retriever
