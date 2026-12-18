"""Compare base and PEFT-adapted generation on fixed evidence."""

import argparse
import gc
import json
import time

from datetime import datetime, timezone
from pathlib import Path

from researchpilot.retrieval import (
    RetrievalConfig,
    get_retriever,
)

from researchpilot.retrieval.baseline import (
    build_baseline_chain,
)

from researchpilot.intelligence.model_factory import (
    build_chat_model,
    resolve_adapter_path,
)


MODEL = "Qwen/Qwen2.5-3B-Instruct"


class FixedEvidence:

    def __init__(self, passages):
        self.passages = passages

    def search(self, query, top_k=None):

        if top_k is None:
            return self.passages

        return self.passages[:top_k]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--adapter", required=True
    )

    parser.add_argument(
        "--questions",
        default="eval/baseline_questions.json",
    )

    parser.add_argument(
        "--limit", type=int, default=None
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    adapter_path = resolve_adapter_path(
        MODEL, args.adapter
    )

    data = json.loads(
        Path(args.questions).read_text()
    )

    questions = data["questions"]

    if args.limit is not None:
        questions = questions[:args.limit]

    cfg = RetrievalConfig.from_env()
    retriever = get_retriever(cfg)

    fixed_evidence = {}

    for q in questions:

        fixed_evidence[q["id"]] = list(
            retriever.search(
                q["question"], top_k=5
            )
        )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%S%fZ")

    output_dir = Path(
        "eval/results/peft_comparison"
    ) / run_id

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    configurations = [
        ("base_qwen", ""),
        ("peft_qwen", str(adapter_path)),
    ]

    records = []

    for name, adapter in configurations:

        print("\nLoading:", name)

        llm = build_chat_model(
            provider="huggingface",
            model=MODEL,
            adapter_path=adapter,
        )

        chain = None

        for q in questions:

            record = {
                "id": q["id"],
                "question": q["question"],
                "pipeline": name,
                "model": MODEL,
                "adapter": adapter or None,
                "response": None,
                "latency_s": None,
                "error": None,
            }

            try:

                chain = build_baseline_chain(
                    FixedEvidence(
                        fixed_evidence[q["id"]]
                    ),
                    llm,
                    top_k=5,
                )

                started = time.perf_counter()

                response = chain.invoke({
                    "query": q["question"],
                    "top_k": 5,
                })

                latency = (
                    time.perf_counter() - started
                )

                record.update({
                    "response": response.model_dump(
                        mode="json"
                    ),
                    "latency_s": round(latency, 3),
                })

                print("\nQuestion:", q["question"])
                print("Answer:", response.answer)

            except Exception as exc:

                record["error"] = str(exc)
                print("Error:", exc)

            records.append(record)

            with (
                output_dir / "answers.jsonl"
            ).open("a", encoding="utf-8") as f:

                f.write(json.dumps(
                    record,
                    ensure_ascii=False,
                    default=str,
                ) + "\n")

        del chain
        del llm
        gc.collect()

    summary = {
        "base_model": MODEL,
        "adapter": str(adapter_path),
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

    print(json.dumps(summary, indent=2))
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()