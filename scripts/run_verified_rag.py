"""Run an initial verified agentic RAG experiment."""

import json
from datetime import datetime, timezone
from pathlib import Path

from researchpilot.retrieval import (
    RetrievalConfig,
    get_retriever,
)
from researchpilot.intelligence.model_factory import build_chat_model
from researchpilot.retrieval.generation import build_agentic_rag
from researchpilot.graph.answer_verification import (
    build_answer_verification_graph,
)
from researchpilot.retrieval.verified_generation import (
    answer_query_verified,
)


cfg = RetrievalConfig.from_env()
retriever = get_retriever(cfg)

llm = build_chat_model(
    provider="huggingface",
    model="Qwen/Qwen2.5-3B-Instruct",
)

retrieval_graph = build_agentic_rag(retriever, llm, cfg)

verification_graph = build_answer_verification_graph(
    llm, max_revisions=2
)

data = json.loads(
    Path("eval/baseline_questions.json").read_text()
)

selected_ids = {"llm-01", "rag-02", "agent-01"}

questions = [
    q for q in data["questions"]
    if q["id"] in selected_ids
]

run_id = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%SZ"
)

output_dir = Path(
    "eval/results/verified_rag"
) / run_id

output_dir.mkdir(parents=True, exist_ok=True)

records = []

for q in questions:

    print("=" * 65)
    print("Question:", q["question"])

    response, trace = answer_query_verified(
        query=q["question"],
        retriever=retriever,
        llm=llm,
        cfg=cfg,
        top_k=5,
        retrieval_graph=retrieval_graph,
        verification_graph=verification_graph,
    )

    print("\nINITIAL ANSWER:")
    print(trace["initial_response"]["answer"])

    print("\nFINAL ANSWER:")
    print(response.answer)

    print("\nVERIFICATION HISTORY:")
    print(json.dumps(
        trace["verification_history"],
        indent=2,
        ensure_ascii=False,
    ))

    print("\nStatus:", trace["status"])
    print("Revisions:", trace["revision_count"])
    print("Latency:", trace["total_latency_s"], "seconds")

    record = {
        "id": q["id"],
        "response": response.model_dump(mode="json"),
        "trace": trace,
    }

    records.append(record)

    with (output_dir / "answers.jsonl").open(
        "a", encoding="utf-8"
    ) as f:
        f.write(json.dumps(
            record, ensure_ascii=False, default=str
        ) + "\n")

summary = {
    "pipeline": "verified_agentic_rag",
    "model": "Qwen/Qwen2.5-3B-Instruct",
    "n_questions": len(records),
    "accepted": sum(
        r["trace"]["status"] == "accepted"
        for r in records
    ),
    "total_revisions": sum(
        r["trace"]["revision_count"]
        for r in records
    ),
}

(output_dir / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("=" * 65)
print(json.dumps(summary, indent=2))
print("Results saved to:", output_dir)