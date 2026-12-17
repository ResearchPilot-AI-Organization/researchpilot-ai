"""Retrieval experiments -> finalized retrieval configuration.

Each variant (embedding model x title-in-embedding) gets its own Chroma collection, is evaluated
on the same query sets and timed. The best variant is written to configs/retrieval.json together
with grading thresholds calibrated on that model's own score distribution.

Selection rule: highest Recall@5 on the primary eval set (gold if labelled, else smoke
known-item), then MRR, then lower p95 latency.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .benchmark import benchmark_search
from .config import DEFAULT_CONFIG_FILE, RetrievalConfig
from .embedder import build_embedder
from .evaluation import EvalQuery, evaluate
from .retriever import SemanticRetriever
from .schema import Chunk
from .vector_store import ChromaVectorStore

log = logging.getLogger(__name__)


@dataclass
class Variant:
    embedding_model: str
    embed_with_title: bool

    @property
    def name(self) -> str:
        model = re.sub(r"[^a-z0-9]+", "-", self.embedding_model.split("/")[-1].lower()).strip("-")
        return f"{model}__{'title' if self.embed_with_title else 'notitle'}"

    @property
    def collection(self) -> str:
        return f"exp_{self.name}"[:60]


def calibrate_thresholds(retriever, queries: Sequence[EvalQuery], per_query: Sequence[dict]) -> dict[str, float]:
    """sufficient = 25th percentile of top-1 scores of queries that hit@5; partial = 0.10 lower."""
    hits = {r["query_id"] for r in per_query if r.get("hit@5")}
    qs = [q for q in queries if q.query_id in hits]
    if not qs:
        return {}
    top1 = [res[0].score for res in retriever.search_batch([q.query for q in qs], top_k=1) if res]
    sufficient = round(float(np.percentile(top1, 25)), 2)
    return {"sufficient_score": sufficient, "partial_score": round(max(sufficient - 0.10, 0.0), 2)}


def run_experiments(
    base_cfg: RetrievalConfig,
    chunks: Sequence[Chunk],
    eval_sets: dict[str, list[EvalQuery]],
    models: Sequence[str],
    title_options: Sequence[bool] = (True, False),
    ks: Sequence[int] = (1, 3, 5, 10),
    latency_queries: int = 50,
    fingerprint: str | None = None,
    embedder_factory=build_embedder,
) -> dict[str, Any]:
    if not eval_sets:
        raise ValueError("need at least one eval set")
    primary = "gold" if "gold" in eval_sets else next(iter(eval_sets))
    rows: list[dict[str, Any]] = []
    for model in models:
        for with_title in title_options:
            v = Variant(model, with_title)
            cfg = copy.deepcopy(base_cfg)
            cfg.embedding_model, cfg.embed_with_title, cfg.collection_name = model, with_title, v.collection
            log.info("=== variant %s ===", v.name)
            embedder = embedder_factory(cfg)
            store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
            manifest = store.index_chunks(chunks, embedder, batch_size=cfg.upsert_batch_size,
                                          embed_with_title=with_title, dataset_fingerprint=fingerprint)
            retriever = SemanticRetriever(store, embedder, cfg.default_top_k, cfg.max_top_k)
            row: dict[str, Any] = {"variant": v.name, "embedding_model": model, "embed_with_title": with_title,
                                   "collection": v.collection, "index_seconds": manifest.get("seconds")}
            reports = {}
            for set_name, queries in eval_sets.items():
                rep = evaluate(retriever, queries, ks=ks)
                reports[set_name] = rep
                for metric in ("recall@5", "precision@5", "mrr", "hit@5"):
                    row[f"{set_name}:{metric}"] = rep["overall"].get(metric)
            lat_q = [q.query for qs in eval_sets.values() for q in qs][:latency_queries]
            lat = benchmark_search(retriever, lat_q, top_k=cfg.default_top_k)
            row["p50_ms"] = lat["single_query"]["p50_ms"]
            row["p95_ms"] = lat["single_query"]["p95_ms"]
            row["thresholds"] = calibrate_thresholds(retriever, eval_sets[primary], reports[primary]["per_query"])
            rows.append(row)

    key = lambda r: (r.get(f"{primary}:recall@5") or 0, r.get(f"{primary}:mrr") or 0, -(r.get("p95_ms") or 0))  # noqa: E731
    best = max(rows, key=key)
    return {"primary_eval_set": primary, "selection_rule": "max Recall@5, then MRR, then lower p95 latency",
            "variants": rows, "best": best}


def finalize_config(base_cfg: RetrievalConfig, results: dict[str, Any],
                    path: str | Path = DEFAULT_CONFIG_FILE) -> Path:
    best = results["best"]
    cfg = copy.deepcopy(base_cfg)
    cfg.embedding_model = best["embedding_model"]
    cfg.embed_with_title = best["embed_with_title"]
    cfg.collection_name = best["collection"]
    cfg.apply(best.get("thresholds") or {})
    keys = ["chunks_path", "embedding_model", "embed_with_title", "persist_dir", "collection_name",
            "default_top_k", "max_retries", "sufficient_score", "partial_score", "min_term_coverage",
            "retry_on_partial", "insufficient_policy"]
    return cfg.save(path, keys=keys, selected_variant=best["variant"],
                    selected_by=f"{results['selection_rule']} on '{results['primary_eval_set']}'",
                    primary_metrics={k: v for k, v in best.items() if k.startswith(results["primary_eval_set"] + ":")})


def save_experiment_results(results: dict[str, Any], out_dir: str | Path) -> Path:
    import pandas as pd

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if k != "thresholds"} for r in results["variants"]]) \
        .to_csv(out / "experiments.csv", index=False)
    (out / "experiments.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return out
