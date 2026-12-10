
import json

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[3]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def load_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


papers = load_json(RAW_DIR / "metadata.json")
documents = load_json(PROCESSED_DIR / "documents.json")
chunks = load_json(PROCESSED_DIR / "chunks.json")


paper_counts = Counter(
    paper["topic"] for paper in papers
)

page_counts = Counter(
    doc["metadata"]["topic"] for doc in documents
)

chunk_counts = Counter(
    chunk["metadata"]["topic"] for chunk in chunks
)

lengths = [
    len(chunk["page_content"])
    for chunk in chunks
]

replacement_characters = sum(
    doc["page_content"].count("\uFFFD")
    for doc in documents
)

statistics = {
    "total_papers": len(papers),
    "total_documents": len(documents),
    "total_chunks": len(chunks),
    "total_topics": len(paper_counts),
    "total_subtopics": len({
        (p["topic"], p["subtopic"])
        for p in papers
    }),
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "average_chunk_length": round(
        sum(lengths) / len(lengths), 2
    ),
    "shortest_chunk": min(lengths),
    "longest_chunk": max(lengths),
    "replacement_characters": replacement_characters,
    "papers_per_topic": dict(paper_counts),
    "pages_per_topic": dict(page_counts),
    "chunks_per_topic": dict(chunk_counts)
}


print("\n" + "=" * 55)
print("RESEARCHPILOT AI - DATASET STATISTICS")
print("=" * 55)

for key, value in statistics.items():

    print(f"{key}: {value}")

output_path = PROCESSED_DIR / "corpus_statistics.json"

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(
        statistics,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nStatistics saved successfully.")
print(f"Output: {output_path}")
