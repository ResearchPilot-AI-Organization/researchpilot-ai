
import json

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[3]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "chunks.json"
OUTPUT_PATH = PROCESSED_DIR / "retrieval_chunks.json"

QUALITY_DIR = PROCESSED_DIR / "quality_review"
QUALITY_DIR.mkdir(parents=True, exist_ok=True)

MAX_REPLACEMENT_CHARACTERS = 9


def save_json(path, data):

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path, "w", encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(path)


with open(INPUT_PATH, encoding="utf-8") as file:
    chunks = json.load(file)


cleaned_chunks = []
excluded_chunks = []

page_number_only = 0
unicode_excluded = 0
unicode_flagged = 0


for chunk in chunks:

    content = chunk["page_content"]
    metadata = chunk["metadata"]

    replacement_count = content.count("\uFFFD")

    # Exclude chunks containing only page numbers
    if content.strip() == str(metadata["page"]):

        page_number_only += 1

        excluded_chunks.append({
            **chunk,
            "exclusion_reason": "Page number only"
        })

        continue

    # Exclude heavily corrupted chunks
    if replacement_count > MAX_REPLACEMENT_CHARACTERS:

        unicode_excluded += 1

        excluded_chunks.append({
            **chunk,
            "exclusion_reason": "Unicode corruption",
            "replacement_count": replacement_count
        })

        continue

    # Preserve and flag minor Unicode issues
    if replacement_count > 0:
        unicode_flagged += 1

    cleaned_chunk = {
        "page_content": content,
        "metadata": {
            **metadata,
            "unicode_issue": replacement_count > 0,
            "replacement_count": replacement_count
        }
    }

    cleaned_chunks.append(cleaned_chunk)


# Validate final dataset

original_papers = {
    chunk["metadata"]["paper_id"]
    for chunk in chunks
}

retained_papers = {
    chunk["metadata"]["paper_id"]
    for chunk in cleaned_chunks
}

chunk_ids = [
    chunk["metadata"]["chunk_id"]
    for chunk in cleaned_chunks
]

assert original_papers == retained_papers, (
    "A research paper lost all its chunks"
)

assert len(chunk_ids) == len(set(chunk_ids)), (
    "Duplicate chunk IDs detected"
)

assert len(chunks) == (
    len(cleaned_chunks) + len(excluded_chunks)
)

assert all(
    0 < len(chunk["page_content"]) <= 1000
    for chunk in cleaned_chunks
)


# Generate final statistics

lengths = [
    len(chunk["page_content"])
    for chunk in cleaned_chunks
]

statistics = {
    "total_papers": len(retained_papers),

    "original_chunks": len(chunks),

    "excluded_page_numbers": page_number_only,

    "excluded_unicode_chunks": unicode_excluded,

    "retained_unicode_flagged_chunks": unicode_flagged,

    "total_excluded_chunks": len(excluded_chunks),

    "final_retrieval_chunks": len(cleaned_chunks),

    "retention_percentage": round(
        len(cleaned_chunks) / len(chunks) * 100,
        4
    ),

    "average_chunk_length": round(
        sum(lengths) / len(lengths), 2
    ),

    "shortest_chunk": min(lengths),

    "longest_chunk": max(lengths),

    "chunks_per_topic": dict(Counter(
        chunk["metadata"]["topic"]
        for chunk in cleaned_chunks
    ))
}


# Export results

save_json(OUTPUT_PATH, cleaned_chunks)

save_json(
    QUALITY_DIR / "excluded_chunks.json",
    excluded_chunks
)

save_json(
    QUALITY_DIR / "final_quality_report.json",
    statistics
)


print("\n" + "=" * 55)
print("RESEARCHPILOT AI - FINAL CORPUS")
print("=" * 55)

for key, value in statistics.items():
    print(f"{key}: {value}")

print("\nFinal corpus validation: PASSED")
print(f"Retrieval dataset saved to: {OUTPUT_PATH}")
print("Original chunks.json preserved.")
