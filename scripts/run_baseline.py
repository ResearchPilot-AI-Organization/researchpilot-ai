"""Run the traditional RAG baseline (configuration A) over a fixed question set.

    python scripts/run_baseline.py                          # all questions, k=5
    python scripts/run_baseline.py -k 8 --limit 3
    python scripts/run_baseline.py --provider fake          # dry run: no LLM calls, no cost

Needs Member 2's retrieval layer (``researchpilot.retrieval``) and a built
Chroma index (``python -m researchpilot.retrieval index``).

Writes ``answers.jsonl`` (one ResearchResponse per question) and
``summary.json`` to ``eval/results/baseline_rag/<run_id>/`` (gitignored).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from researchpilot.intelligence.model_factory import PROVIDERS, build_chat_model, model_name  # noqa: E402
from researchpilot.retrieval.baseline import DEFAULT_TOP_K, Retriever, build_baseline_chain  # noqa: E402

DEFAULT_QUESTIONS = ROOT_DIR / "eval" / "baseline_questions.json"
DEFAULT_OUT_DIR = ROOT_DIR / "eval" / "results" / "baseline_rag"


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Read ``[{"id", "domain", "question"}, ...]`` from .json or .jsonl."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        items = data["questions"] if isinstance(data, dict) else data
    questions = []
    for i, item in enumerate(items, 1):
        if isinstance(item, str):
            item = {"question": item}
        if not str(item.get("question", "")).strip():
            raise ValueError(f"{path}: entry {i} has no question")
        questions.append({"id": f"q{i:02d}", **item})
    return questions


def load_retriever() -> Retriever:
    try:
        from researchpilot.retrieval import RetrievalConfig, get_retriever
    except ImportError as exc:
        raise SystemExit(
            f"Cannot load Member 2's retrieval layer ({exc}).\n"
            "Merge the retrieval branch, install requirements-retrieval.txt, "
            "and build the index: python -m researchpilot.retrieval index"
        ) from exc
    return get_retriever(RetrievalConfig.from_env())


def _mean(values: Sequence[float], digits: int = 3) -> float | None:
    return round(statistics.mean(values), digits) if values else None


def summarize(records: Sequence[dict[str, Any]], **run_info: Any) -> dict[str, Any]:
    ok = [r for r in records if "error" not in r]
    return {
        **run_info,
        "n_questions": len(records),
        "n_answered": len(ok),
        "n_errors": len(records) - len(ok),
        "grounded_rate": _mean([float(r["grounded"]) for r in ok]),
        "insufficient_evidence_rate": _mean([float(r["insufficient_evidence"]) for r in ok]),
        "mean_citations": _mean([len(r["citations"]) for r in ok], 2),
        "mean_distinct_papers_cited": _mean([len({c["paper_id"] for c in r["citations"]}) for r in ok], 2),
        "invalid_citation_markers": sum(len(r["invalid_citation_markers"]) for r in ok),
        "uncited_answers": [r["id"] for r in ok if not r["citations"] and not r["insufficient_evidence"]],
        "mean_latency_s": _mean([r["latency_s"] for r in ok], 2),
    }


def run(questions: Sequence[dict[str, Any]], retriever: Retriever, llm, top_k: int,
        out_dir: Path, run_id: str | None = None, echo: bool = True) -> tuple[Path, dict[str, Any]]:
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    chain = build_baseline_chain(retriever, llm, top_k)

    records: list[dict[str, Any]] = []
    with (run_dir / "answers.jsonl").open("w", encoding="utf-8") as fh:
        for q in questions:
            base = {"id": q["id"], "domain": q.get("domain"), "top_k": top_k}
            started = time.perf_counter()
            try:
                response = chain.invoke({"query": q["question"], "top_k": top_k})
                record = {**base, **response.model_dump(), "latency_s": round(time.perf_counter() - started, 3)}
            except Exception as exc:  # keep going; one failure shouldn't end the run
                record = {**base, "query": q["question"], "error": f"{type(exc).__name__}: {exc}"}
            records.append(record)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            if echo:
                _print_record(record)

    summary = summarize(records, run_id=run_id, pipeline="traditional_rag", model=model_name(llm), top_k=top_k)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir, summary


def _print_record(record: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"[{record['id']}] {record['query']}")
    if "error" in record:
        print(f"  ERROR: {record['error']}")
        return
    if record["insufficient_evidence"]:
        print("  (insufficient evidence)")
    print(record["answer"])
    for c in record["citations"]:
        print(f"  {c['reference']}")
    if record["invalid_citation_markers"]:
        print(f"  WARNING: cited numbers with no passage: {record['invalid_citation_markers']}")


def main(argv: Sequence[str] | None = None, *, retriever: Retriever | None = None, llm=None) -> int:
    parser = argparse.ArgumentParser(description="Run the traditional RAG baseline.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("-k", "--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default=None,
                        help="overrides RP_LLM_PROVIDER; 'fake' makes no LLM calls")
    parser.add_argument("--model", default=None, help="overrides RP_LLM_MODEL")
    parser.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    # Windows prints to a pipe or file in cp1252, which can't encode characters from
    # PDF text (e.g. the "ﬁ" ligature) and would crash the run. Print UTF-8 instead.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    questions = load_questions(args.questions)[: args.limit]
    retriever = retriever or load_retriever()
    llm = llm or build_chat_model(args.provider, args.model, effort=args.effort)

    run_dir, summary = run(questions, retriever, llm, args.top_k, args.out, args.run_id, echo=not args.quiet)
    print("=" * 72)
    print(json.dumps(summary, indent=2))
    print(f"Results written to {run_dir}")
    return 1 if summary["n_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
