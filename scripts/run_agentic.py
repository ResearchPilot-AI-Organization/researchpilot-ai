"""Run the agentic RAG pipeline (LangGraph retrieval loop + Member 3's generator) over the
same fixed question set as the traditional baseline, and optionally compare the two.

    python scripts/run_agentic.py                                   # all questions
    python scripts/run_agentic.py --provider fake --limit 3         # dry run: no LLM calls
    python scripts/run_agentic.py --compare eval/results/baseline_rag/<run_id>

Output mirrors scripts/run_baseline.py (same ids, same ResearchResponse records), plus an
``agentic`` block per answer (retries, queries tried, evidence status, retrieval timings):
    eval/results/agentic_rag/<run_id>/answers.jsonl, summary.json[, comparison.md]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (ROOT_DIR / "src", ROOT_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_baseline import DEFAULT_QUESTIONS, _print_record, load_questions, load_retriever, summarize  # noqa: E402

from researchpilot.intelligence.model_factory import PROVIDERS, build_chat_model, model_name  # noqa: E402
from researchpilot.retrieval.config import RetrievalConfig  # noqa: E402
from researchpilot.retrieval.generation import PIPELINE_NAME, answer_query_agentic, build_agentic_rag  # noqa: E402

DEFAULT_OUT_DIR = ROOT_DIR / "eval" / "results" / "agentic_rag"
COMPARE_KEYS = ("grounded_rate", "insufficient_evidence_rate", "mean_citations", "mean_distinct_papers_cited",
                "invalid_citation_markers", "mean_latency_s")


def summarize_agentic(records: Sequence[dict[str, Any]], **run_info: Any) -> dict[str, Any]:
    summary = summarize(records, **run_info)
    traces = [r["agentic"] for r in records if "agentic" in r]
    if traces:
        summary.update({
            "mean_retries": round(statistics.mean(t["retries"] for t in traces), 3),
            "retry_distribution": dict(sorted(Counter(t["retries"] for t in traces).items())),
            "evidence_status": dict(Counter(t["evidence_status"] for t in traces)),
            "retrieval_insufficient_rate": round(statistics.mean(float(bool(t["retrieval_insufficient"]))
                                                                 for t in traces), 3),
            "mean_retrieval_ms": round(statistics.mean(
                t["timings_ms"].get("total_ms", 0) - t["timings_ms"].get("generate", 0) for t in traces), 1),
        })
    return summary



def compare(agentic_dir: Path, baseline_dir: Path) -> str:
    agentic_dir = Path(agentic_dir).resolve()
    baseline_dir = Path(baseline_dir)

    # Support both absolute paths and run IDs relative to baseline_rag.
    if not baseline_dir.is_absolute():
        baseline_dir = ROOT_DIR / "eval" / "results" / "baseline_rag" / baseline_dir

    baseline_dir = baseline_dir.resolve()

    if not (baseline_dir / "summary.json").is_file():
        raise FileNotFoundError(
            f"Baseline summary.json not found in: {baseline_dir}"
        )

    a = json.loads((agentic_dir / "summary.json").read_text(encoding="utf-8"))
    b = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))

    load = lambda d: {
        r["id"]: r
        for r in map(
            json.loads,
            (d / "answers.jsonl").read_text(encoding="utf-8").splitlines()
        )
        if "error" not in r
    }

    ra, rb = load(agentic_dir), load(baseline_dir)

    lines = [
        "# Traditional RAG vs agentic RAG", "",
        f"Baseline: `{baseline_dir.name}` ({b.get('model')}) · "
        f"Agentic: `{agentic_dir.name}` ({a.get('model')})", "",
        "| Metric | Traditional (A) | Agentic | Δ |",
        "|---|---|---|---|"
    ]

    for k in COMPARE_KEYS:
        va, vb = a.get(k), b.get(k)
        delta = (
            f"{va - vb:+.3f}"
            if isinstance(va, (int, float)) and isinstance(vb, (int, float))
            else "—"
        )
        lines.append(f"| {k} | {vb} | {va} | {delta} |")

    for k in ("mean_retries", "retrieval_insufficient_rate", "mean_retrieval_ms"):
        if k in a:
            lines.append(f"| {k} | — | {a[k]} | — |")

    lines += [
        "",
        "| id | baseline grounded | agentic grounded | baseline papers | agentic papers | retries |",
        "|---|---|---|---|---|---|"
    ]

    for qid in sorted(set(ra) & set(rb)):
        x, y = rb[qid], ra[qid]
        lines.append(
            f"| {qid} | {x['grounded']} | {y['grounded']} | "
            f"{len({c['paper_id'] for c in x['citations']})} | "
            f"{len({c['paper_id'] for c in y['citations']})} | "
            f"{y.get('agentic', {}).get('retries', '—')} |"
        )

    return "\n".join(lines) + "\n"



def run(questions, retriever, llm, top_k: int, out_dir: Path, cfg: RetrievalConfig,
        run_id: str | None = None, echo: bool = True) -> tuple[Path, dict[str, Any]]:
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    graph = build_agentic_rag(retriever, llm, cfg)
    records: list[dict[str, Any]] = []
    with (run_dir / "answers.jsonl").open("w", encoding="utf-8") as fh:
        for q in questions:
            base = {"id": q["id"], "domain": q.get("domain"), "top_k": top_k}
            started = time.perf_counter()
            try:
                response, trace = answer_query_agentic(q["question"], retriever, llm, cfg, top_k=top_k,
                                                       graph=graph, with_trace=True)
                record = {**base, **response.model_dump(mode="json"),
                          "latency_s": round(time.perf_counter() - started, 3), "agentic": trace}
            except Exception as exc:  # keep going
                record = {**base, "query": q["question"], "error": f"{type(exc).__name__}: {exc}"}
            records.append(record)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            if echo:
                _print_record(record)
                if "agentic" in record:
                    t = record["agentic"]
                    print(f"  [agentic] evidence={t['evidence_status']} retries={t['retries']} "
                          f"queries={t['query_history']}")
    summary = summarize_agentic(records, run_id=run_id, pipeline=PIPELINE_NAME, model=model_name(llm), top_k=top_k,
                                max_retries=cfg.max_retries, insufficient_policy=cfg.insufficient_policy,
                                retry_on_partial=cfg.retry_on_partial, embedding_model=cfg.embedding_model)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir, summary


def main(argv: Sequence[str] | None = None, *, retriever=None, llm=None, cfg: RetrievalConfig | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the agentic RAG pipeline.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("-k", "--top-k", type=int, default=None, help="default: retrieval config default_top_k")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--policy", choices=["abstain", "generate"], default=None,
                        help="insufficient-evidence policy (default from retrieval config)")
    parser.add_argument("--compare", type=Path, default=None, help="baseline run dir to compare against")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    cfg = cfg or RetrievalConfig.from_env()
    if args.policy:
        cfg.insufficient_policy = args.policy
    top_k = args.top_k or cfg.default_top_k
    questions = load_questions(args.questions)[: args.limit]
    retriever = retriever or load_retriever()
    llm = llm or build_chat_model(args.provider, args.model)

    run_dir, summary = run(questions, retriever, llm, top_k, args.out, cfg, args.run_id, echo=not args.quiet)
    print("=" * 72)
    print(json.dumps(summary, indent=2))
    if args.compare:
        table = compare(run_dir, args.compare)
        (run_dir / "comparison.md").write_text(table, encoding="utf-8")
        print(table)
    print(f"Results written to {run_dir}")
    return 1 if summary["n_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
