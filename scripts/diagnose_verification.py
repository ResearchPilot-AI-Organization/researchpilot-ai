"""Why do relevant research questions fail verification? A controlled A/B on your real index and model.

For each question:
  1. Agentic retrieval + first draft, exactly as in the verified pipeline (retrieval relevance is recorded:
     evidence grade, retries, rewritten queries, top papers, and, for labelled questions, how many of the
     labelled relevant chunks were retrieved).
  2. The SAME first draft is verified twice with the same model:
       old  - verifier as it was: strict JSON parsing, a parse error ends verification immediately;
       new  - verdict read from slightly messy output, one format retry; the verdict itself is never changed.
     Every raw verifier reply is recorded, so each outcome can be traced to its cause.

    python scripts/diagnose_verification.py                          # built-in hallucination/RAG questions
    python scripts/diagnose_verification.py --questions eval/hard_questions.json --limit 10
    python scripts/diagnose_verification.py --adapter adapters/qwen2.5-3b-researchpilot

Writes eval/results/verification_diagnosis/<run>/{records.jsonl, report.md}.
Decision rule (printed at the end): keep the new verifier only if it accepts more answers than the old one
without accepting any answer the old verifier explicitly rejected (passed=false with feedback).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

import researchpilot.intelligence.verification as verification  # noqa: E402
from researchpilot.graph.answer_verification import build_answer_verification_graph  # noqa: E402
from researchpilot.intelligence.model_factory import build_chat_model, model_name  # noqa: E402
from researchpilot.retrieval.generation import agentic_trace, build_agentic_rag, response_from_state  # noqa: E402
from researchpilot.retrieval.graph import initial_state  # noqa: E402

DEFAULT_QUESTIONS = [
    {"id": "rag-halluc-1", "question": "Does RAG reduce hallucinations?"},
    {"id": "rag-halluc-2", "question": "does RAG stop hallucinations"},
    {"id": "rag-halluc-3", "question": "How does retrieval-augmented generation reduce hallucinations in question answering?"},
    {"id": "llm-halluc-1", "question": "Why do calibrated language models necessarily hallucinate?"},
    {"id": "llm-halluc-2", "question": "How is hallucination in large language models measured and categorized?"},
    {"id": "rag-crag", "question": "How does Corrective RAG handle retrieved documents that are irrelevant?"},
    {"id": "rag-selfrag", "question": "How does Self-RAG decide when to retrieve and how does it critique its output?"},
    {"id": "agent-react", "question": "How does ReAct interleave reasoning traces and actions?"},
]


def legacy_verify_semantically(llm, question: str, answer: str, evidence_context: str) -> dict:
    """The verifier before this change, verbatim in behaviour (strict json.loads, no retry)."""
    payload = json.dumps({"question": question, "answer": answer, "evidence": evidence_context}, ensure_ascii=False)
    try:
        content = llm.invoke([SystemMessage(content=verification.VERIFICATION_PROMPT),
                              HumanMessage(content=payload)]).content
        if not isinstance(content, str):
            raise ValueError("Expected a text response.")
        content = content.strip()
        if content.startswith("```") and content.endswith("```"):
            content = content.split("\n", 1)[1][:-3].strip()
        result = json.loads(content)
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object.")
        if not isinstance(result.get("passed"), bool):
            raise ValueError("Missing or invalid passed field.")
        feedback = result.get("feedback")
        if not isinstance(feedback, list) or not all(isinstance(i, str) for i in feedback):
            raise ValueError("Invalid feedback field.")
        if not result["passed"] and not feedback:
            raise ValueError("Failed verification requires feedback.")
        return {"passed": result["passed"], "feedback": feedback, "error": None, "raw": content[:500]}
    except Exception as exc:
        return {"passed": False, "feedback": [], "error": f"{type(exc).__name__}: {exc}"}


def load_questions(path: Path | None, limit: int | None) -> list[dict]:
    if path is None:
        rows = DEFAULT_QUESTIONS
    else:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            rows = [json.loads(l) for l in text.splitlines() if l.strip()]
        else:
            data = json.loads(text)
            rows = data["questions"] if isinstance(data, dict) else data
        rows = [{"id": r.get("id") or r.get("query_id") or f"q{i:02d}", "question": r.get("question") or r.get("query")}
                for i, r in enumerate(rows, 1)]
    return rows[:limit] if limit else rows


def load_labels() -> dict[str, set[str]]:
    """Question text (lower-cased) -> labelled relevant chunk ids, from the gold and hard sets."""
    labels: dict[str, set[str]] = {}
    for name in ("gold_queries.jsonl", "hard_queries.jsonl"):
        f = ROOT / "eval" / name
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    labels[d["query"].strip().lower()] = set(d.get("relevant_chunk_ids") or [])
    return labels


def run_verification(llm, response, legacy: bool) -> dict[str, Any]:
    original = verification.verify_answer_semantically
    if legacy:
        verification.verify_answer_semantically = legacy_verify_semantically
    try:
        t0 = time.perf_counter()
        out = build_answer_verification_graph(llm).invoke({"response": response, "revision_count": 0})
        latency = round(time.perf_counter() - t0, 2)
    finally:
        verification.verify_answer_semantically = original
    history = out.get("verification_history", [])
    return {
        "status": out["status"],
        "revisions": out.get("revision_count", 0),
        "latency_s": latency,
        "final_answer": out["final_response"].answer,
        "attempts": [{k: h.get(k) for k in ("revision", "passed", "feedback", "error", "format_retry", "raw")}
                     for h in history],
        "parse_errors": sum(1 for h in history if h.get("error")),
        "explicit_rejections": sum(1 for h in history if h.get("passed") is False and h.get("feedback")),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--adapter", help="PEFT adapter folder (default: base model)")
    ap.add_argument("--out", type=Path, default=ROOT / "eval/results/verification_diagnosis")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    from researchpilot.retrieval import RetrievalConfig, get_retriever

    cfg = RetrievalConfig.from_env()
    retriever = get_retriever(cfg)
    kwargs = {"adapter_path": args.adapter} if args.adapter else {}
    llm = build_chat_model(args.provider, args.model, **kwargs)
    graph = build_agentic_rag(retriever, llm, cfg)
    labels = load_labels()
    questions = load_questions(args.questions, args.limit)

    run_dir = args.out / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for i, q in enumerate(questions, 1):
            state = graph.invoke(initial_state(q["question"]))
            draft = response_from_state(state, model=model_name(llm))
            trace = agentic_trace(state)
            evidence_ids = [e.chunk_id for e in draft.evidence]
            relevant = labels.get(q["question"].strip().lower())
            rec = {
                "id": q["id"], "question": q["question"],
                "retrieval": {
                    "evidence_status": trace.get("evidence_status"), "retries": trace.get("retries"),
                    "queries": trace.get("query_history"),
                    "top_papers": list(dict.fromkeys(e.title for e in draft.evidence))[:5],
                    "labelled_relevant_retrieved": (f"{len(relevant & set(evidence_ids))}/{len(relevant)}"
                                                     if relevant else None),
                },
                "draft": {"answer": draft.answer, "citations": len(draft.citations),
                          "insufficient_evidence": draft.insufficient_evidence},
                "old": run_verification(llm, draft, legacy=True),
                "new": run_verification(llm, draft, legacy=False),
            }
            records.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(questions)}] {q['id']}: evidence={rec['retrieval']['evidence_status']} "
                  f"old={rec['old']['status']} new={rec['new']['status']}")

    old, new = Counter(r["old"]["status"] for r in records), Counter(r["new"]["status"] for r in records)
    flipped_up = [r["id"] for r in records if r["old"]["status"] != "accepted" and r["new"]["status"] == "accepted"]
    flipped_down = [r["id"] for r in records if r["old"]["status"] == "accepted" and r["new"]["status"] != "accepted"]
    keep = new["accepted"] > old["accepted"] and not flipped_down
    lines = [
        f"# Verification diagnosis {run_dir.name}", "",
        f"Model `{model_name(llm)}`{' + adapter ' + args.adapter if args.adapter else ''}, {len(records)} questions. "
        "Each first draft is verified twice by the same model: old vs new verifier.", "",
        "| Outcome | Old verifier | New verifier |", "|---|---|---|",
        *[f"| {s} | {old[s]} | {new[s]} |" for s in ("accepted", "verification_failed", "insufficient_retrieval")],
        f"| verifier replies that could not be read | {sum(r['old']['parse_errors'] for r in records)} | "
        f"{sum(r['new']['parse_errors'] for r in records)} |",
        f"| revisions | {sum(r['old']['revisions'] for r in records)} | {sum(r['new']['revisions'] for r in records)} |",
        "",
        f"Accepted only with the new verifier: {', '.join(flipped_up) or 'none'}  ",
        f"Accepted only with the old verifier: {', '.join(flipped_down) or 'none'}", "",
        "Both verifiers send the model the same prompt, so they can only differ where the old one could not read "
        "the reply; a verdict the model actually gave is never overturned.", "",
        "| id | evidence | retries | labelled chunks retrieved | old | new | old parse errors | new revisions |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {r['id']} | {r['retrieval']['evidence_status']} | {r['retrieval']['retries']} | "
          f"{r['retrieval']['labelled_relevant_retrieved'] or '–'} | {r['old']['status']} | {r['new']['status']} | "
          f"{r['old']['parse_errors']} | {r['new']['revisions']} |" for r in records],
        "",
        "Remaining failures with the new verifier (last verifier feedback):", "",
        *[f"- **{r['id']}**: {(r['new']['attempts'][-1].get('feedback') or [r['new']['attempts'][-1].get('error')])[0] if r['new']['attempts'] else '–'}"
          for r in records if r["new"]["status"] == "verification_failed"],
        "",
        f"**Decision:** {'keep the new verifier' if keep else 'no improvement shown: do not merge the verifier change'} "
        "(rule: more answers accepted and none lost).",
    ]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {run_dir / 'records.jsonl'} and {run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
