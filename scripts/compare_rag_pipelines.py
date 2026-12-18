"""Compare traditional, agentic, and verified agentic RAG."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from researchpilot.retrieval import (
    RetrievalConfig,
    get_retriever,
)

from researchpilot.intelligence.model_factory import (
    build_chat_model,
)

from researchpilot.retrieval.baseline import (
    build_baseline_chain,
)

from researchpilot.retrieval.generation import (
    build_agentic_rag,
    answer_query_agentic,
)

from researchpilot.graph.answer_verification import (
    build_answer_verification_graph,
)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--questions",
        default="eval/baseline_questions.json",
    )
    args = parser.parse_args()

    data = json.loads(
        Path(args.questions).read_text()
    )

    questions = data["questions"]

    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be at least 1")
        questions = questions[:args.limit]

    cfg = RetrievalConfig.from_env()
    retriever = get_retriever(cfg)

    llm = build_chat_model(
        provider="huggingface",
        model="Qwen/Qwen2.5-3B-Instruct",
    )

    baseline = build_baseline_chain(
        retriever, llm, top_k=5
    )

    retrieval_graph = build_agentic_rag(
        retriever, llm, cfg
    )

    verification_graph = build_answer_verification_graph(
        llm, max_revisions=2
    )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output_dir = Path(
        "eval/results/pipeline_comparison"
    ) / run_id

    output_dir.mkdir(parents=True, exist_ok=True)

    records = []

    def save_record(
        q, pipeline, response=None,
        latency=None, trace=None, error=None
    ):

        record = {
            "id": q["id"],
            "question": q["question"],
            "domain": q.get("domain"),
            "pipeline": pipeline,
            "response": (
                response.model_dump(mode="json")
                if response is not None else None
            ),
            "latency_s": (
                round(latency, 3)
                if latency is not None else None
            ),
            "trace": trace or {},
            "error": error,
        }

        records.append(record)

        with (output_dir / "answers.jsonl").open(
            "a", encoding="utf-8"
        ) as f:
            f.write(json.dumps(
                record,
                ensure_ascii=False,
                default=str,
            ) + "\n")

        print(pipeline, "| latency:", record["latency_s"])

        if error:
            print("Error:", error)
        elif response is not None:
            print("Answer:", response.answer)

    for i, q in enumerate(questions, start=1):

        question = q["question"]

        print("\n" + "=" * 65)
        print(f"Question {i}/{len(questions)}")
        print(question)

        # Pipeline A: Traditional RAG

        try:
            start = time.perf_counter()

            response_a = baseline.invoke({
                "query": question,
                "top_k": 5,
            })

            latency_a = time.perf_counter() - start

            save_record(
                q, "traditional_rag",
                response_a, latency_a
            )

        except Exception as exc:
            save_record(
                q, "traditional_rag",
                error=str(exc)
            )

        # Pipeline B: Agentic RAG

        try:
            start = time.perf_counter()

            response_b, trace_b = answer_query_agentic(
                query=question,
                retriever=retriever,
                llm=llm,
                cfg=cfg,
                top_k=5,
                graph=retrieval_graph,
                with_trace=True,
            )

            latency_b = time.perf_counter() - start

            save_record(
                q, "agentic_rag",
                response_b, latency_b, trace_b
            )

        except Exception as exc:
            save_record(
                q, "agentic_rag",
                error=str(exc)
            )

            save_record(
                q, "verified_agentic_rag",
                error="Agentic draft unavailable."
            )

            continue

        # Pipeline C: Verify the exact draft from B

        try:
            start = time.perf_counter()

            state = verification_graph.invoke({
                "response": response_b,
                "revision_count": 0,
            })

            verification_latency = (
                time.perf_counter() - start
            )

            response_c = state[
                "final_response"
            ].model_copy(update={
                "pipeline": "verified_agentic_rag"
            })

            trace_c = {
                "status": state["status"],
                "revision_count": state.get(
                    "revision_count", 0
                ),
                "verification_history": state.get(
                    "verification_history", []
                ),
                "revision_error": state.get(
                    "revision_error"
                ),
                "retrieval_trace": trace_b,
                "verification_latency_s": round(
                    verification_latency, 3
                ),
            }

            save_record(
                q, "verified_agentic_rag",
                response_c,
                latency_b + verification_latency,
                trace_c,
            )

        except Exception as exc:
            save_record(
                q, "verified_agentic_rag",
                error=str(exc)
            )

    summary = {
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "top_k": 5,
        "questions_file": args.questions,
        "n_questions": len(questions),
        "n_records": len(records),
        "n_errors": sum(
            r["error"] is not None
            for r in records
        ),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n" + "=" * 65)
    print(json.dumps(summary, indent=2))
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()