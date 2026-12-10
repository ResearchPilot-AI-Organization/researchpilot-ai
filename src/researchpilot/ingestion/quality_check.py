
import json
import csv

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[3]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

QUALITY_DIR = PROCESSED_DIR / "quality_review"
QUALITY_DIR.mkdir(parents=True, exist_ok=True)

MIN_REVIEW_LENGTH = 100


def load_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_csv(filename, rows, fields):

    path = QUALITY_DIR / filename

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


papers = load_json(RAW_DIR / "metadata.json")

documents = load_json(
    PROCESSED_DIR / "documents.json"
)

chunks = load_json(
    PROCESSED_DIR / "chunks.json"
)


# 1. Identify very short chunks

short_chunks = []

for chunk in chunks:

    content = chunk["page_content"]
    metadata = chunk["metadata"]

    if len(content.strip()) < MIN_REVIEW_LENGTH:

        short_chunks.append({
            "chunk_id": metadata["chunk_id"],
            "title": metadata["title"],
            "topic": metadata["topic"],
            "page": metadata["page"],
            "length": len(content),
            "content": content,
            "source_url": metadata["source_url"]
        })


# 2. Identify Unicode extraction issues

unicode_issues = []

for document in documents:

    content = document["page_content"]
    metadata = document["metadata"]

    count = content.count("\uFFFD")

    if count > 0:

        position = content.index("\uFFFD")

        unicode_issues.append({
            "paper_id": metadata["paper_id"],
            "title": metadata["title"],
            "page": metadata["page"],
            "replacement_count": count,
            "affected_text": content[
                max(0, position - 100):
                position + 200
            ],
            "source_url": metadata["source_url"]
        })


# 3. Identify exact repeated chunk text

text_counts = Counter(
    chunk["page_content"].strip()
    for chunk in chunks
)

duplicate_groups = sum(
    count > 1
    for count in text_counts.values()
)

duplicate_chunks = sum(
    count - 1
    for count in text_counts.values()
    if count > 1
)


# 4. Prepare paper relevance review

paper_review = []

for paper in papers:

    paper_review.append({
        "paper_id": paper["paper_id"],
        "title": paper["title"],
        "topic": paper["topic"],
        "subtopic": paper["subtopic"],
        "abstract": paper["abstract"],
        "published": paper["published"],
        "source_url": paper["source_url"],
        "relevance_status": "Pending review",
        "license_status": "Pending review",
        "notes": ""
    })


# 5. Generate review files

save_csv(
    "short_chunks.csv",
    short_chunks,
    [
        "chunk_id", "title", "topic",
        "page", "length", "content",
        "source_url"
    ]
)

save_csv(
    "unicode_issues.csv",
    unicode_issues,
    [
        "paper_id", "title", "page",
        "replacement_count",
        "affected_text", "source_url"
    ]
)

save_csv(
    "paper_review.csv",
    paper_review,
    [
        "paper_id", "title", "topic",
        "subtopic", "abstract", "published",
        "source_url", "relevance_status",
        "license_status", "notes"
    ]
)


# 6. Generate quality statistics

report = {
    "total_papers": len(papers),
    "total_documents": len(documents),
    "total_chunks": len(chunks),

    "short_chunk_threshold": MIN_REVIEW_LENGTH,

    "short_chunks": len(short_chunks),

    "short_chunk_percentage": round(
        len(short_chunks) / len(chunks) * 100,
        4
    ),

    "pages_with_unicode_issues": len(
        unicode_issues
    ),

    "papers_with_unicode_issues": len({
        row["paper_id"]
        for row in unicode_issues
    }),

    "total_replacement_characters": sum(
        row["replacement_count"]
        for row in unicode_issues
    ),

    "duplicate_text_groups": duplicate_groups,
    "extra_duplicate_text_chunks": duplicate_chunks,

    "papers_pending_relevance_review": len(papers)
}


with open(
    QUALITY_DIR / "quality_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)


print("\n" + "=" * 55)
print("RESEARCHPILOT AI - DATA QUALITY REPORT")
print("=" * 55)

for key, value in report.items():
    print(f"{key}: {value}")

print("\nQuality review completed successfully!")
print(f"Reports saved to: {QUALITY_DIR}")
