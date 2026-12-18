"""Manual evaluation of selected RAG answers."""

import json
import random
from pathlib import Path
from statistics import mean

RUN_DIR = Path(
    "eval/results/pipeline_comparison/20261218T172319859226Z"
)

SELECTED_IDS = {
    "llm-01",
    "rag-02",
    "agent-01",
}

DIMENSIONS = [
    "faithfulness",
    "citation_correctness",
    "completeness",
    "relevance",
]

records = [
    json.loads(line)
    for line in (RUN_DIR / "answers.jsonl").read_text().splitlines()
    if line.strip()
]

groups = {}

for record in records:

    if record["id"] not in SELECTED_IDS:
        continue

    response = record["response"]

    if response is None:
        continue

    key = json.dumps({
        "question": record["question"],
        "answer": response["answer"],
        "evidence": response.get("evidence", []),
        "citations": response.get("citations", []),
    }, sort_keys=True)

    if key not in groups:
        groups[key] = {
            "record": record,
            "pipelines": [],
        }

    groups[key]["pipelines"].append(record["pipeline"])

cases = list(groups.values())

random.Random(42).shuffle(cases)

results = []

print("Unique answers to evaluate:", len(cases))

for i, case in enumerate(cases, 1):

    record = case["record"]
    response = record["response"]

    print("\n" + "=" * 65)
    print(f"REVIEW {i}/{len(cases)}")

    print("\nQUESTION:")
    print(record["question"])

    print("\nANSWER:")
    print(response["answer"])

    print("\nRETRIEVED EVIDENCE:")

    for passage in response.get("evidence", []):
        print(f"\n[{passage['marker']}] {passage['title']}")
        print(passage["text"])

    print("\nRESOLVED CITATIONS:")

    for citation in response.get("citations", []):
        print(citation.get("reference", citation))

    print("\nScore each dimension:")
    print("0 = Poor, 1 = Partial, 2 = Strong")

    scores = {}

    for dimension in DIMENSIONS:

        value = input(f"{dimension}: ").strip()

        while value not in ("0", "1", "2"):
            value = input("Enter 0, 1, or 2: ").strip()

        scores[dimension] = int(value)

    notes = input("Brief notes: ").strip()

    for pipeline in case["pipelines"]:
        results.append({
            "id": record["id"],
            "pipeline": pipeline,
            "scores": scores.copy(),
            "notes": notes,
        })

    (RUN_DIR / "human_scores.json").write_text(
        json.dumps(results, indent=2)
    )

summary = {}

for pipeline in sorted({
    r["pipeline"] for r in results
}):

    rows = [
        r for r in results
        if r["pipeline"] == pipeline
    ]

    summary[pipeline] = {
        "n_reviewed": len(rows)
    }

    for dimension in DIMENSIONS:
        summary[pipeline][dimension] = round(
            mean(r["scores"][dimension] for r in rows),
            3,
        )

(RUN_DIR / "human_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nHUMAN EVALUATION COMPLETE")
print(json.dumps(summary, indent=2))