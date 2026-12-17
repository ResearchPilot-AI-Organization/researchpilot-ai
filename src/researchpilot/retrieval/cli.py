"""Command-line interface for the retrieval layer.

    python -m researchpilot.retrieval validate
    python -m researchpilot.retrieval index [--rebuild]
    python -m researchpilot.retrieval search "query" -k 5 [--domain RAG] [--json]
    python -m researchpilot.retrieval ask "question" -k 5      # agentic pipeline (retry loop + evidence)
    python -m researchpilot.retrieval experiment --models BAAI/bge-small-en-v1.5 BAAI/bge-base-en-v1.5
    python -m researchpilot.retrieval benchmark                # response times
    python -m researchpilot.retrieval report                   # eval/results/RETRIEVAL_REPORT.md
    python -m researchpilot.retrieval make-smoke-eval
    python -m researchpilot.retrieval label-sheet   # -> CSV to mark relevant passages
    python -m researchpilot.retrieval apply-labels  # CSV marks -> eval/gold_queries.jsonl
    python -m researchpilot.retrieval evaluate --eval-set eval/gold_queries.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import RetrievalConfig


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--chunks", dest="chunks_path", help="chunk dataset (.jsonl/.json/.parquet/.csv)")
    p.add_argument("--chroma-dir", dest="persist_dir", help="ChromaDB persistence directory")
    p.add_argument("--collection", dest="collection_name")
    p.add_argument("--model", dest="embedding_model", help="Sentence-Transformers model name")
    p.add_argument("--device", help="cpu / cuda / mps (default: auto)")
    p.add_argument("--field-map", nargs="*", default=[], metavar="CANON=SOURCE",
                   help="map dataset columns, e.g. text=body page_start=page")
    p.add_argument("--no-strict", action="store_true", help="count/domain mismatches are warnings")
    p.add_argument("-v", "--verbose", action="store_true")


def _config(args) -> RetrievalConfig:
    field_map = dict(item.split("=", 1) for item in args.field_map)
    return RetrievalConfig.from_env(
        chunks_path=args.chunks_path, persist_dir=args.persist_dir,
        collection_name=args.collection_name, embedding_model=args.embedding_model,
        device=args.device, field_map=field_map or None,
        strict=False if args.no_strict else None,
    )


def cmd_validate(args, cfg) -> int:
    from .loader import load_chunks

    _, report = load_chunks(cfg, raise_on_error=False)
    print(json.dumps(report.to_dict(), indent=2, default=str) if args.json else report.summary())
    return 0 if report.ok else 1


def cmd_index(args, cfg) -> int:
    from .embedder import build_embedder
    from .loader import load_chunks
    from .vector_store import ChromaVectorStore

    chunks, report = load_chunks(cfg)
    print(report.summary())
    if args.limit:
        chunks = chunks[: args.limit]
        print(f"--limit: indexing first {len(chunks)} chunks only")
    store = ChromaVectorStore(cfg.persist_dir, cfg.collection_name)
    manifest = store.index_chunks(
        chunks, build_embedder(cfg),
        batch_size=cfg.upsert_batch_size, embed_with_title=cfg.embed_with_title,
        rebuild=args.rebuild, dataset_fingerprint=report.stats.get("fingerprint"),
    )
    print("\nIndex manifest:\n" + json.dumps(manifest, indent=2))
    if manifest["count"] != len(chunks):
        print(f"WARNING: collection holds {manifest['count']} vectors but dataset has {len(chunks)} chunks "
              "(stale ids from an older dataset?). Consider --rebuild.")
    return 0


def cmd_search(args, cfg) -> int:
    from .retriever import SemanticRetriever, format_results

    retriever = SemanticRetriever.from_config(cfg)
    queries = [args.query] if args.query else [l.strip() for l in sys.stdin if l.strip()]
    for q in queries:
        res = retriever.search(q, top_k=args.top_k, domain=args.domain, min_score=args.min_score)
        if args.json:
            print(json.dumps({"query": q, "results": [p.to_dict() for p in res]}, ensure_ascii=False, indent=2))
        else:
            print(format_results(q, res))
    return 0


def cmd_ask(args, cfg) -> int:
    from .graph import build_agentic_pipeline, run_retrieval, summarize_timings
    from .retriever import SemanticRetriever

    if args.llm:
        cfg.generator = "researchpilot.retrieval.generation:generate"   # Member 3's chain + RP_LLM_PROVIDER
    if args.generator:
        cfg.generator = args.generator
    if args.policy:
        cfg.insufficient_policy = args.policy
    graph = build_agentic_pipeline(SemanticRetriever.from_config(cfg), cfg)
    out = run_retrieval(graph, args.question, top_k=args.top_k, domain=args.domain, max_retries=args.max_retries)
    if args.json:
        print(json.dumps({k: v for k, v in out.items() if k != "attempts"}, ensure_ascii=False, indent=2, default=str))
        return 0
    print(f'Question: "{args.question}"')
    print(f"evidence={out.get('evidence_status')}  last grade={out.get('retrieval_grade')}  "
          f"retries={out.get('retry_count', 0)}  insufficient={out.get('insufficient_evidence')}")
    print(f"feedback: {out.get('retrieval_feedback', '')}")
    print("queries tried:", out.get("query_history"))
    print("timings (ms):", summarize_timings(out))
    for e in out.get("errors", []):
        print("error:", e)
    if out.get("answer"):
        print("\nANSWER:\n" + out["answer"])
    for c in (out.get("generation") or {}).get("response", {}).get("citations", []):
        print("  " + c.get("reference", ""))
    print("\nEVIDENCE:")
    for p in out.get("retrieved_passages", []):
        snippet = " ".join(p["text"].split())[:220]
        print(f"[{p['rank']}] score={p['score']:.3f}  {p['citation']}\n    {snippet}…\n")
    return 0


def cmd_benchmark(args, cfg) -> int:
    from .benchmark import benchmark_graph, benchmark_search, cold_start
    from .evaluation import load_eval_set
    from .graph import build_retrieval_graph

    startup, retriever = cold_start(cfg)
    queries = [q.query for q in load_eval_set(args.eval_set)][: args.n] if Path(args.eval_set).exists() else []
    if not queries:
        raise SystemExit(f"no queries in {args.eval_set}")
    result = {"startup": startup,
              "search": benchmark_search(retriever, queries, top_k=cfg.default_top_k),
              "agentic_loop": benchmark_graph(build_retrieval_graph(retriever, cfg=cfg), queries, top_k=cfg.default_top_k)}
    print(json.dumps(result, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved -> {out}")
    return 0


def cmd_experiment(args, cfg) -> int:
    from .evaluation import EvalQuery, load_eval_set, make_smoke_eval_set
    from .experiments import finalize_config, run_experiments, save_experiment_results
    from .loader import load_chunks

    chunks, report = load_chunks(cfg)
    sets = {}
    gold_path = Path(args.eval_set)
    if gold_path.exists():
        gold = [q for q in load_eval_set(gold_path) if q.labelled]
        if gold:
            sets["gold"] = gold
    smoke = [EvalQuery(r["query_id"], r["query"], set(r["relevant_chunk_ids"]), set(), r.get("domain"))
             for r in make_smoke_eval_set(chunks, n_known_item=args.n_smoke) if r["type"] == "known_item"]
    if smoke:
        sets["smoke_known_item"] = smoke
    if not sets:
        raise SystemExit("No evaluation queries: label eval/gold_queries.jsonl first")
    titles = {"both": (True, False), "on": (True,), "off": (False,)}[args.title]
    results = run_experiments(cfg, chunks, sets, models=args.models or [cfg.embedding_model], title_options=titles,
                              fingerprint=report.stats.get("fingerprint"))
    out = save_experiment_results(results, args.out)
    ps = results["primary_eval_set"]
    print(f"\nprimary eval set: {ps}")
    for v in results["variants"]:
        mark = "  <== best" if v is results["best"] else ""
        print(f"  {v['variant']:<40} R@5={v[ps + ':recall@5']:.3f}  P@5={v[ps + ':precision@5']:.3f}  "
              f"MRR={v[ps + ':mrr']:.3f}  p95={v['p95_ms']}ms{mark}")
    print(f"saved {out / 'experiments.csv'}")
    if not args.no_save_config:
        path = finalize_config(cfg, results, args.config_out)
        print(f"finalized config -> {path}  (picked up automatically by every command)")
    return 0


def cmd_report(args, cfg) -> int:
    from .report import build_report

    rep = build_report(cfg, out_dir=args.out, gold_path=args.eval_set, n_smoke=args.n_smoke, n_latency=args.n,
                       hard_path=args.hard_set)
    print((Path(args.out) / "RETRIEVAL_REPORT.md").read_text(encoding="utf-8"))
    return 0


def cmd_make_smoke_eval(args, cfg) -> int:
    from .evaluation import make_smoke_eval_set
    from .loader import load_chunks

    chunks, _ = load_chunks(cfg)
    rows = make_smoke_eval_set(chunks, n_known_item=args.n)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} smoke-test queries to {out}")
    return 0


def cmd_evaluate(args, cfg) -> int:
    from .evaluation import evaluate, format_report, load_eval_set, save_report
    from .retriever import SemanticRetriever

    retriever = SemanticRetriever.from_config(cfg)
    if args.graph:
        from .graph import GraphRetriever, build_retrieval_graph

        retriever = GraphRetriever(build_retrieval_graph(retriever, cfg=cfg), retriever)
    queries = load_eval_set(args.eval_set)
    report = evaluate(retriever, queries, ks=args.ks, level=args.level, domain_filter=args.domain_filter)
    out = save_report(report, args.out)
    print(format_report(report, headline_k=5))
    print(f"\nSaved summary.json, per_query.jsonl, report.txt to {out}")
    return 0


def cmd_label_sheet(args, cfg) -> int:
    import csv

    from .evaluation import load_eval_set
    from .retriever import SemanticRetriever

    retriever = SemanticRetriever.from_config(cfg)
    queries = load_eval_set(args.eval_set)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["query_id", "query", "rank", "relevant", "chunk_id", "paper_id", "title", "pages", "domain", "score", "text"])
        for q in queries:
            seen: set[str] = set()
            pools = [retriever.search(q.query, top_k=args.k)]
            if q.domain:  # pool from a domain-restricted run too, to reduce single-system bias
                pools.append(retriever.search(q.query, top_k=args.k, domain=q.domain))
            for res in pools:
                for p in res:
                    if p.chunk_id in seen:
                        continue
                    seen.add(p.chunk_id)
                    mark = "1" if (p.chunk_id in q.relevant_chunk_ids) else ""
                    w.writerow([q.query_id, q.query, len(seen), mark, p.chunk_id, p.paper_id, p.title,
                                p.pages, p.domain, f"{p.score:.3f}", " ".join(p.text.split())[: args.chars]])
                    n += 1
    print(f"Wrote {n} candidate rows for {len(queries)} queries to {out}\n"
          "Put 1 in the 'relevant' column for passages that answer the query, then run apply-labels.")
    return 0


def cmd_apply_labels(args, cfg) -> int:
    import csv
    from collections import defaultdict

    rel_chunks: dict[str, set[str]] = defaultdict(set)
    rel_papers: dict[str, set[str]] = defaultdict(set)
    with open(args.sheet, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("relevant", "")).strip().lower() in {"1", "y", "yes", "x", "true"}:
                rel_chunks[row["query_id"]].add(row["chunk_id"])
                rel_papers[row["query_id"]].add(row["paper_id"])
    src = Path(args.eval_set)
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    labelled = 0
    for r in rows:
        qid = r["query_id"]
        if qid in rel_chunks:
            r["relevant_chunk_ids"] = sorted(set(r.get("relevant_chunk_ids") or []) | rel_chunks[qid])
            r["relevant_paper_ids"] = sorted(set(r.get("relevant_paper_ids") or []) | rel_papers[qid])
            labelled += 1
    out = Path(args.out or args.eval_set)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Labelled {labelled}/{len(rows)} queries -> {out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m researchpilot.retrieval")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate", help="load + validate the chunk dataset")
    _add_common(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("index", help="embed chunks and build the persistent Chroma index")
    _add_common(p)
    p.add_argument("--rebuild", action="store_true", help="drop and rebuild the collection")
    p.add_argument("--limit", type=int, help="index only the first N chunks (quick test)")
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("search", help="semantic search (query arg or one per line on stdin)")
    _add_common(p)
    p.add_argument("query", nargs="?")
    p.add_argument("-k", "--top-k", type=int, default=None)
    p.add_argument("--domain", choices=["LLM", "RAG", "Agentic AI"])
    p.add_argument("--min-score", type=float)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("ask", help="retrieval with LangGraph feedback + bounded retry loop")
    _add_common(p)
    p.add_argument("question")
    p.add_argument("-k", "--top-k", type=int, default=None)
    p.add_argument("--domain", choices=["LLM", "RAG", "Agentic AI"])
    p.add_argument("--max-retries", type=int, default=None)
    p.add_argument("--generator", help="module:function for Member 3's generator "
                   "(demo: researchpilot.retrieval.graph:extractive_generator)")
    p.add_argument("--llm", action="store_true",
                   help="answer with Member 3's generation chain (model from RP_LLM_PROVIDER / RP_LLM_MODEL)")
    p.add_argument("--policy", choices=["abstain", "generate"], help="insufficient-evidence policy")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("experiment", help="compare configurations and write the finalized configs/retrieval.json")
    _add_common(p)
    p.add_argument("--models", nargs="+", help="embedding models to compare (default: current model)")
    p.add_argument("--title", choices=["both", "on", "off"], default="both", help="embed title with chunk text")
    p.add_argument("--eval-set", default="eval/gold_queries.jsonl")
    p.add_argument("--n-smoke", type=int, default=150)
    p.add_argument("--out", default="eval/results")
    p.add_argument("--config-out", default="configs/retrieval.json")
    p.add_argument("--no-save-config", action="store_true")
    p.set_defaults(fn=cmd_experiment)

    p = sub.add_parser("benchmark", help="response times: cold start, search and agentic loop latency")
    _add_common(p)
    p.add_argument("--eval-set", default="eval/gold_queries.jsonl")
    p.add_argument("-n", type=int, default=50)
    p.add_argument("--out", default="eval/results/benchmark.json")
    p.set_defaults(fn=cmd_benchmark)

    p = sub.add_parser("report", help="full retrieval evaluation report -> eval/results/RETRIEVAL_REPORT.md")
    _add_common(p)
    p.add_argument("--eval-set", default="eval/gold_queries.jsonl")
    p.add_argument("--n-smoke", type=int, default=150)
    p.add_argument("-n", type=int, default=50, help="queries used for latency measurement")
    p.add_argument("--hard-set", default="eval/hard_queries.jsonl", help="vague/abbreviated query set ('' to skip)")
    p.add_argument("--out", default="eval/results")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("make-smoke-eval", help="generate an automatic sanity-check eval set")
    _add_common(p)
    p.add_argument("--n", type=int, default=150, help="number of known-item queries")
    p.add_argument("--out", default="eval/smoke_queries.jsonl")
    p.set_defaults(fn=cmd_make_smoke_eval)

    p = sub.add_parser("evaluate", help="Recall@k / Precision@k / MRR on a labelled query set")
    _add_common(p)
    p.add_argument("--eval-set", default="eval/gold_queries.jsonl")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    p.add_argument("--level", choices=["auto", "chunk", "paper"], default="auto")
    p.add_argument("--domain-filter", action="store_true", help="restrict each query to its domain")
    p.add_argument("--graph", action="store_true", help="evaluate the LangGraph feedback/retry loop")
    p.add_argument("--out", default="eval/results/latest")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("label-sheet", help="CSV of top-k candidates per query for manual relevance labelling")
    _add_common(p)
    p.add_argument("--eval-set", default="eval/gold_queries.jsonl")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--chars", type=int, default=600, help="passage characters shown per row")
    p.add_argument("--out", default="eval/labeling/gold_candidates.csv")
    p.set_defaults(fn=cmd_label_sheet)

    p = sub.add_parser("apply-labels", help="write relevance marks from the CSV back into the eval set")
    _add_common(p)
    p.add_argument("--sheet", default="eval/labeling/gold_candidates.csv")
    p.add_argument("--eval-set", default="eval/gold_queries.jsonl")
    p.add_argument("--out", help="output path (default: overwrite --eval-set)")
    p.set_defaults(fn=cmd_apply_labels)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose or args.cmd == "index" else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = _config(args)
    try:
        return args.fn(args, cfg)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        if args.verbose:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
