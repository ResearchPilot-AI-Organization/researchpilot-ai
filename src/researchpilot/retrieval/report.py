"""Retrieval evaluation report (Member 2 deliverable).

Runs everything needed and writes eval/results/RETRIEVAL_REPORT.md + report.json:
  configuration, corpus validation, effectiveness (single-shot vs agentic loop, per domain),
  agentic workflow behaviour (retries, evidence status), response times, and experiment results.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from .benchmark import benchmark_graph, benchmark_search, cold_start
from .config import RetrievalConfig, load_callable
from .evaluation import EvalQuery, evaluate, load_eval_set, make_smoke_eval_set
from .graph import GraphRetriever, RetrievalNodes, build_retrieval_graph
from .loader import load_chunks

log = logging.getLogger(__name__)
METRICS = ("recall@5", "precision@5", "mrr", "hit@5")
MEMBER1_TRANSFORMER = "researchpilot.graph.query_transform:transform_query"


def _eval_sets(chunks, gold_path: Path, n_smoke: int, hard_path: Path | None = None) -> dict[str, list[EvalQuery]]:
    sets: dict[str, list[EvalQuery]] = {}
    if gold_path.exists():
        gold = [q for q in load_eval_set(gold_path) if q.labelled]
        if gold:
            sets["gold"] = gold
    if hard_path is not None and hard_path.exists():
        hard = [q for q in load_eval_set(hard_path) if q.labelled]
        if hard:
            sets["hard"] = hard
    smoke = [EvalQuery(r["query_id"], r["query"], set(r.get("relevant_chunk_ids", [])), set(), r.get("domain"))
             for r in make_smoke_eval_set(chunks, n_known_item=n_smoke) if r["type"] == "known_item"]
    if smoke:
        sets["smoke_known_item"] = smoke
    if not sets:
        raise ValueError(f"No evaluation queries: label {gold_path} or provide longer chunks for the smoke set")
    return sets


def _fmt(v: Any) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def _methods(retriever, cfg: RetrievalConfig) -> dict[str, Any]:
    """single-shot, the configured agentic loop, and the other rewriter for comparison:
    rule-based when a transformer is configured, Member 1's when none is (if importable)."""
    from .graph import GraderConfig

    configured = cfg.query_transformer
    if configured == MEMBER1_TRANSFORMER:
        label = "agentic loop (Member 1 transform)"
    elif configured:
        label = f"agentic loop ({configured})"
    else:
        label = "agentic loop (rule-based rewrite)"
    methods: dict[str, Any] = {"single-shot": retriever,
                               label: GraphRetriever(build_retrieval_graph(retriever, cfg=cfg), retriever)}
    if configured:
        rule_nodes = RetrievalNodes(retriever, None, GraderConfig.from_config(cfg), cfg.default_top_k,
                                    cfg.max_retries, cfg.retry_on_partial)
        methods["agentic loop (rule-based rewrite)"] = GraphRetriever(
            build_retrieval_graph(retriever, cfg=cfg, nodes=rule_nodes), retriever)
    else:
        try:
            transformer = load_callable(MEMBER1_TRANSFORMER)
        except (ImportError, AttributeError):
            transformer = None
        if transformer is not None:
            nodes = RetrievalNodes.from_config(retriever, cfg, transformer)
            methods["agentic loop (Member 1 transform)"] = GraphRetriever(
                build_retrieval_graph(retriever, cfg=cfg, nodes=nodes), retriever)
    return methods


def build_report(cfg: RetrievalConfig, out_dir: str | Path = "eval/results",
                 gold_path: str | Path = "eval/gold_queries.jsonl", n_smoke: int = 150,
                 n_latency: int = 50, retriever=None,
                 hard_path: str | Path | None = "eval/hard_queries.jsonl") -> dict[str, Any]:
    out_dir, gold_path = Path(out_dir), Path(gold_path)
    hard_path = Path(hard_path) if hard_path else None
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks, validation = load_chunks(cfg)
    if retriever is None:
        startup, retriever = cold_start(cfg)
    else:
        startup = {}
    graph = build_retrieval_graph(retriever, cfg=cfg)
    methods = _methods(retriever, cfg)

    sets = _eval_sets(chunks, gold_path, n_smoke, hard_path)
    effectiveness: dict[str, Any] = {}
    for name, queries in sets.items():
        reports = {label: evaluate(r, queries) for label, r in methods.items()}
        single = reports["single-shot"]
        effectiveness[name] = {"n_queries": single["overall"]["n_queries"],
                               "methods": {label: rep["overall"] for label, rep in reports.items()},
                               "by_domain_single": single["by_domain"]}
    primary = "gold" if "gold" in sets else next(iter(sets))

    lat_queries = [q.query for qs in sets.values() for q in qs][:n_latency]
    latency = {"startup": startup,
               "search": benchmark_search(retriever, lat_queries, top_k=cfg.default_top_k),
               "agentic_loop": benchmark_graph(graph, lat_queries, top_k=cfg.default_top_k)}
    hard_behaviour = (benchmark_graph(graph, [q.query for q in sets["hard"]], top_k=cfg.default_top_k)
                      if "hard" in sets else None)

    exp_path = out_dir / "experiments.json"
    experiments = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else None

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {k: v for k, v in cfg.to_dict().items() if k not in {"field_map", "query_prefix", "document_prefix"}},
        "config_source": Path(getattr(cfg, "_source_file", "defaults/env")).as_posix(),
        "validation": {"stats": validation.stats, "warnings": validation.warnings},
        "primary_eval_set": primary,
        "effectiveness": effectiveness,
        "latency": latency,
        "hard_set_behaviour": hard_behaviour,
        "experiments": experiments,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out_dir / "RETRIEVAL_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(r: dict[str, Any]) -> str:
    c, eff, lat, primary = r["config"], r["effectiveness"], r["latency"], r["primary_eval_set"]
    p = eff[primary]
    single = p["methods"]["single-shot"]
    loop_label = next(k for k in p["methods"] if k.startswith("agentic loop"))   # the configured loop
    loop = p["methods"][loop_label]
    L: list[str] = []
    L += [f"# ResearchPilot — Retrieval Evaluation Report", "",
          f"_Generated {r['generated_at']} · Member 2 (Retrieval & Agentic Workflow)_", "",
          "## 1. Summary", "",
          f"On the **{primary}** set ({p['n_queries']} queries), single-shot semantic search reaches "
          f"**Recall@5 = {single['recall@5']:.3f}**, **Precision@5 = {single['precision@5']:.3f}** "
          f"and **MRR = {single['mrr']:.3f}** (Hit@5 = {single['hit@5']:.3f}). The agentic retrieval loop "
          f"(assessment → conditional rewrite → bounded retry) reaches Recall@5 = {loop['recall@5']:.3f}, "
          f"Precision@5 = {loop['precision@5']:.3f} and MRR = {loop['mrr']:.3f}. "
          f"Median end-to-end latency of the loop is {lat['agentic_loop']['end_to_end'].get('p50_ms', '—')} ms "
          f"(p95 {lat['agentic_loop']['end_to_end'].get('p95_ms', '—')} ms).", ""]
    if "hard" in eff:
        h = eff["hard"]["methods"]
        best = max(h, key=lambda k: (h[k]["recall@5"], h[k]["mrr"]))
        L += [f"On the **hard** set ({eff['hard']['n_queries']} vague or abbreviated rewordings of the gold questions, "
              f"same relevance labels), single-shot Recall@5 is {h['single-shot']['recall@5']:.3f}; the best method is "
              f"**{best}** (Recall@5 = {h[best]['recall@5']:.3f}, MRR = {h[best]['mrr']:.3f}).", ""]
    if primary != "gold":
        L += ["> ⚠️ The gold set is not labelled yet, so the headline numbers come from the automatic "
              "known-item smoke set. Label `eval/gold_queries.jsonl` and regenerate this report.", ""]

    L += ["## 2. Final retrieval configuration", "",
          f"Source: `{r['config_source']}`", "", "| Setting | Value |", "|---|---|"]
    for k in ("embedding_model", "embed_with_title", "collection_name", "default_top_k", "max_retries",
              "sufficient_score", "partial_score", "min_term_coverage", "retry_on_partial", "insufficient_policy",
              "query_transformer", "generator"):
        L.append(f"| `{k}` | `{c.get(k)}` |")
    L.append("")

    s = r["validation"]["stats"]
    L += ["## 3. Corpus", "",
          f"{s.get('n_chunks'):,} chunks from {s.get('n_papers')} papers · chunks per domain: {s.get('domains')} · "
          f"fingerprint `{s.get('fingerprint')}`", ""]
    for w in r["validation"]["warnings"]:
        L.append(f"- Warning: {w}")
    L.append("")

    L += ["## 4. Retrieval effectiveness", "",
          "| Eval set | Method | Queries | Recall@5 | Precision@5 | MRR@10 | Hit@5 |", "|---|---|---|---|---|---|---|"]
    for name, e in eff.items():
        for label, o in e["methods"].items():
            L.append(f"| {name} | {label} | {e['n_queries']} | " + " | ".join(_fmt(o.get(m)) for m in METRICS) + " |")
    L += ["", f"**Per domain ({primary}, single-shot):**", "",
          "| Domain | Queries | Recall@5 | Precision@5 | MRR | Hit@5 |", "|---|---|---|---|---|---|"]
    for d, o in p["by_domain_single"].items():
        L.append(f"| {d} | {o.get('n_queries')} | " + " | ".join(_fmt(o.get(m)) for m in METRICS) + " |")
    L.append("")

    a = lat["agentic_loop"]
    L += ["## 5. Agentic workflow behaviour", "",
          f"- Accepted on the first attempt (no rewrite needed): **{a['accepted_first_attempt_rate']:.0%}** of queries "
          f"(retry_on_partial=`{c.get('retry_on_partial')}`)",
          f"- Mean retries per query: **{a['mean_retries']}** (distribution {a['retry_distribution']})",
          f"- Final evidence status: {a['evidence_status']}",
          f"- Insufficient-evidence rate: **{a['insufficient_evidence_rate']:.0%}** "
          f"(policy: `{c.get('insufficient_policy')}`)",
          f"- Errors raised inside the loop: {a['errors']}", ""]
    hb = r.get("hard_set_behaviour")
    if hb:
        L += [f"On the hard set the loop rewrote more often: accepted on the first attempt for "
              f"**{hb['accepted_first_attempt_rate']:.0%}**, mean retries **{hb['mean_retries']}**, "
              f"evidence status {hb['evidence_status']}.", ""]

    sq = lat["search"]["single_query"]
    L += ["## 6. Response times", "", "| Measurement | p50 (ms) | p95 (ms) | mean (ms) |", "|---|---|---|---|",
          f"| Semantic search (embed + vector search) | {sq.get('p50_ms')} | {sq.get('p95_ms')} | {sq.get('mean_ms')} |",
          f"| Agentic loop, end to end | {a['end_to_end'].get('p50_ms')} | {a['end_to_end'].get('p95_ms')} | {a['end_to_end'].get('mean_ms')} |",
          "", f"Batch throughput: {lat['search']['batch_throughput_qps']} queries/s.  "]
    if lat.get("startup"):
        L.append(f"Cold start (model + index load): {lat['startup']['model_and_index_load_ms']} ms; "
                 f"first query: {lat['startup']['first_query_ms']} ms.  ")
    L.append("Mean time per node: " + ", ".join(f"`{k}` {v} ms" for k, v in a["per_node_mean_ms"].items()))
    L.append("")

    if r.get("experiments"):
        ex = r["experiments"]
        ps = ex["primary_eval_set"]
        L += ["## 7. Configuration experiments", "",
              f"Selection rule: {ex['selection_rule']} on `{ps}`.", "",
              "| Variant | Recall@5 | Precision@5 | MRR | p95 ms | Index time (s) |", "|---|---|---|---|---|---|"]
        for v in ex["variants"]:
            mark = " ✅" if v["variant"] == ex["best"]["variant"] else ""
            L.append(f"| {v['variant']}{mark} | {_fmt(v.get(ps + ':recall@5'))} | {_fmt(v.get(ps + ':precision@5'))} | "
                     f"{_fmt(v.get(ps + ':mrr'))} | {v.get('p95_ms')} | {v.get('index_seconds')} |")
        L.append("")

    L += ["## 8. Method and limitations", "",
          "- **Metrics** are macro-averaged over queries. Recall@5 = share of relevant items in the top 5; "
          "Precision@5 = relevant results in the top 5 ÷ 5; MRR = 1 / rank of the first relevant result (depth 10).",
          "- **Smoke known-item** queries are sentences copied from random chunks. They test the pipeline, not answer "
          "quality, and generic academic sentences make them pessimistic.",
          "- **Hard** queries are vague, abbreviated or keyword-only rewordings of the gold questions and reuse their "
          "relevance labels, to test whether query rewriting recovers relevant passages.",
          "- **Gold** relevance labels were LLM-assisted and spot-checked by the author. They were pooled from the system's own top-10 results (global and domain-filtered), "
          "which can favour the configuration used for labelling.",
          "- **Assessment thresholds** are heuristic (top-1 cosine + keyword coverage), calibrated on the primary set.",
          "- **Latency** was measured on the machine that generated this report; GPU vs CPU changes it substantially.", ""]
    return "\n".join(L)
