"""Run the full ResearchPilot assistant (main orchestration graph).

Interactive (asks you to clarify vague questions and to approve answers):
    python scripts/run_research_assistant.py "How does Self-RAG decide when to retrieve?"
    python scripts/run_research_assistant.py                     # prompt loop; empty line to quit

Batch (no pauses: answers are auto-approved, vague questions return the clarification question):
    python scripts/run_research_assistant.py --questions eval/baseline_questions.json
    -> eval/results/research_assistant/<run_id>/{results.jsonl, summary.md}

Other options:
    --provider fake            dry run without a model (checks the wiring only)
    --no-approval              release verified answers without the human-approval step
    --llm-router               let the LLM route questions the rules can't decide
    --draw                     print the graph as a Mermaid diagram and exit
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchpilot.graph.orchestrator import (  # noqa: E402
    build_research_assistant, pending, resume, start, summarize,
)

LINE = "=" * 70


def load_questions(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["questions"] if isinstance(data, dict) else data
    out = []
    for i, r in enumerate(rows, 1):
        r = {"question": r} if isinstance(r, str) else r
        out.append({"id": r.get("id") or r.get("query_id") or f"q{i:02d}",
                    "question": r.get("question") or r.get("query")})
    return out


def print_result(s: dict) -> None:
    print(f"\n{LINE}\nSTATUS: {s['status']}   ROUTE: {s['route']} ({s['route_source']}: {s['route_reason']})")
    print("PATH:  " + " -> ".join(s["path"]))
    if s["retrieval"]:
        r = s["retrieval"]
        print(f"RETRIEVAL: evidence={r['evidence_status']} retries={r['retries']} queries={r['query_history']}")
    if s["verification_status"]:
        print(f"VERIFICATION: {s['verification_status']}  automatic revisions={s['automatic_revisions']}  "
              f"human revisions={s['human_revisions']}")
    print(f"\n{s['answer'] or '(no answer released)'}")
    for ref in s["references"]:
        print("  " + ref)
    print(f"\ntime: {s['timings_ms'].get('total_ms', 0) / 1000:.1f}s in graph nodes\n{LINE}")


def ask_reviewer(request: dict) -> dict:
    print(f"\n{LINE}\nAPPROVAL NEEDED\n{LINE}\nQuestion: {request['question']}\n\n{request['answer']}\n")
    for c in request.get("citations", []):
        print("  " + c.get("reference", str(c)))
    while True:
        choice = input("\n[a]pprove / [r]eject / [c]hange request: ").strip().lower()
        if choice in {"a", "approve"}:
            return {"action": "approve"}
        if choice in {"r", "reject"}:
            return {"action": "reject", "feedback": input("Reason (optional): ").strip()}
        if choice in {"c", "change", "request_changes"}:
            feedback = input("What should change? ").strip()
            if feedback:
                return {"action": "request_changes", "feedback": feedback}


def run_interactive(graph, question: str, top_k: int | None) -> dict:
    result, config = start(graph, question, top_k=top_k)
    while (request := pending(result)):
        if request["type"] == "clarification":
            print(f"\n{request['clarification_question']}")
            result = resume(graph, config, input("> ").strip())
        else:
            result = resume(graph, config, ask_reviewer(request))
    s = summarize(result)
    print_result(s)
    return s


def run_batch(graph, questions: list[dict], top_k: int | None, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            result, config = start(graph, q["question"], top_k=top_k)
            while (request := pending(result)):          # batch: approve whatever passed verification
                result = resume(graph, config, {"action": "approve"} if request["type"] != "clarification" else "")
            s = {"id": q["id"], **summarize(result)}
            rows.append(s)
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(questions)}] {q['id']}: {s['route']} -> {s['status']} "
                  f"({s['timings_ms'].get('total_ms', 0) / 1000:.1f}s)")
    total = [r["timings_ms"].get("total_ms", 0) / 1000 for r in rows]
    lines = [
        f"# Research assistant run {out_dir.name}", "",
        f"Questions: {len(rows)}", "",
        "| Route | Count |", "|---|---|", *[f"| {k} | {v} |" for k, v in Counter(r["route"] for r in rows).items()], "",
        "| Final status | Count |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in Counter(r["status"] for r in rows).items()], "",
        f"Answers with citations: {sum(bool(r['references']) for r in rows)} / {len(rows)}  ",
        f"Questions that needed retrieval retries: {sum(bool(r['retrieval'] and r['retrieval']['retries']) for r in rows)}  ",
        f"Answers revised by the verifier: {sum(r['automatic_revisions'] > 0 for r in rows)}  ",
        f"Latency: mean {statistics.mean(total):.1f}s, max {max(total):.1f}s" if total else "", "",
        "| id | route | status | retries | revisions | time (s) |", "|---|---|---|---|---|---|",
        *[f"| {r['id']} | {r['route']} | {r['status']} | {(r['retrieval'] or {}).get('retries', '')} | "
          f"{r['automatic_revisions']} | {t:.1f} |" for r, t in zip(rows, total)],
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("question", nargs="?")
    p.add_argument("--questions", type=Path, help="batch mode: .json ({questions: [...]}) or .jsonl file")
    p.add_argument("--provider", help="LLM provider (default RP_LLM_PROVIDER, else huggingface)")
    p.add_argument("--model", help="model id (default: provider default, Qwen2.5-3B-Instruct for huggingface)")
    p.add_argument("--top-k", type=int)
    p.add_argument("--no-approval", action="store_true", help="skip the human-approval step")
    p.add_argument("--llm-router", action="store_true", help="LLM routes questions the rules can't decide")
    p.add_argument("--out", type=Path, default=ROOT / "eval/results/research_assistant")
    p.add_argument("--draw", action="store_true", help="print the graph as Mermaid and exit")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    from researchpilot.intelligence.model_factory import build_chat_model
    from researchpilot.retrieval import RetrievalConfig, get_retriever

    cfg = RetrievalConfig.from_env()
    llm = build_chat_model("fake" if args.draw else args.provider, args.model)
    batch = args.questions is not None
    graph = build_research_assistant(
        get_retriever(cfg) if not args.draw else None, llm, cfg,
        router_llm=llm if args.llm_router else None,
        require_approval=not args.no_approval,
        interactive=not batch,
    )
    if args.draw:
        print(graph.get_graph().draw_mermaid())
        return 0
    if batch:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = run_batch(graph, load_questions(args.questions), args.top_k, args.out / run_id)
        print(f"\nWrote {out / 'results.jsonl'} and {out / 'summary.md'}")
        return 0
    if args.question:
        run_interactive(graph, args.question, args.top_k)
        return 0
    while (q := input("\nQuestion (empty to quit): ").strip()):
        run_interactive(graph, q, args.top_k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
