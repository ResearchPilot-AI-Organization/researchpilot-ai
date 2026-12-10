
import arxiv
import json
import time
import re
import requests

from collections import Counter
from arxiv_client import RAW_DIR, download_pdf


PAPERS_PER_SUBTOPIC = 10
METADATA_PATH = RAW_DIR / "metadata.json"

TOPICS = {

    "LLM": {

        "Architecture":
            'ti:transformer OR abs:"language model architecture"',

        "Training":
            'abs:"instruction tuning" OR abs:"LLM pretraining"',

        "PEFT":
            'abs:"parameter efficient fine tuning" OR ti:LoRA OR ti:QLoRA',

        "Hallucinations":
            'abs:hallucination AND abs:"language models"',

        "Evaluation":
            'abs:"large language models" AND (abs:evaluation OR abs:reasoning)'
    },

    "Agentic AI": {

        "Autonomous Agents":
            'abs:"LLM agents" OR abs:"autonomous language agents"',

        "Multi-Agent Systems":
            'abs:"multi-agent" AND abs:"language models"',

        "Tool Use":
            'abs:"tool use" AND abs:"language models"',

        "Planning":
            'abs:planning AND abs:"LLM agents"',

        "Self-Correction":
            'abs:"self-reflection" OR abs:"LLM self-correction"'
    },

    "RAG": {

        "RAG Foundations":
            'abs:"retrieval augmented generation"',

        "Dense Retrieval":
            'abs:"dense retrieval" OR abs:"text embeddings"',

        "Advanced RAG":
            'abs:"agentic RAG" OR abs:"adaptive RAG" OR abs:"graph RAG"',

        "Query Optimization":
            '(abs:"query rewriting" OR abs:reranking) AND abs:retrieval',

        "RAG Evaluation":
            'abs:"retrieval augmented generation" AND (abs:evaluation OR abs:faithfulness)'
    }
}


def canonical_id(paper_id):

    # Remove version number for duplicate detection
    return re.sub(r"v\d+$", "", paper_id)


def load_existing_papers():

    if not METADATA_PATH.exists():
        return []

    with open(METADATA_PATH, encoding="utf-8") as file:
        papers = json.load(file)

    # Preserve the original five RAG papers
    for paper in papers:
        paper.setdefault("topic", "RAG")
        paper.setdefault("subtopic", "RAG Foundations")

    return papers


def save_metadata(papers):

    temporary_path = METADATA_PATH.with_suffix(".tmp")

    with open(
        temporary_path, "w", encoding="utf-8"
    ) as file:

        json.dump(
            papers,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(METADATA_PATH)


def ensure_pdf(paper):

    pdf_path = RAW_DIR / paper["pdf_file"]

    if pdf_path.exists():

        with open(pdf_path, "rb") as file:
            if file.read(5) == b"%PDF-":
                return

    # Use the original PDF URL returned by arXiv
    url = paper["pdf_url"]

    if url.startswith("http://"):
        url = url.replace("http://", "https://", 1)

    time.sleep(3.2)

    temporary_path = pdf_path.with_suffix(".part")

    try:
        download_pdf(url, temporary_path)
        temporary_path.replace(pdf_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def collect_corpus():

    papers = load_existing_papers()

    existing_ids = {
        canonical_id(paper["paper_id"])
        for paper in papers
    }

    save_metadata(papers)

    # Restore any missing PDFs from existing metadata
    for paper in papers:
        ensure_pdf(paper)

    client = arxiv.Client(
        page_size=40,
        delay_seconds=3.2,
        num_retries=3
    )

    for topic, subtopics in TOPICS.items():

        for subtopic, query in subtopics.items():

            print("\n" + "=" * 50)
            print(f"Topic: {topic}")
            print(f"Subtopic: {subtopic}")

            count = sum(
                paper["topic"] == topic
                and paper["subtopic"] == subtopic
                for paper in papers
            )

            if count >= PAPERS_PER_SUBTOPIC:
                print("Already completed.")
                continue

            search = arxiv.Search(
                query=(
                    "(cat:cs.CL OR cat:cs.AI "
                    "OR cat:cs.LG OR cat:cs.IR)"
                    f" AND ({query})"
                ),
                max_results=40,
                sort_by=arxiv.SortCriterion.Relevance
            )

            time.sleep(3.2)

            for result in client.results(search):

                if count >= PAPERS_PER_SUBTOPIC:
                    break

                paper_id = result.entry_id.split("/abs/")[-1]

                unique_id = canonical_id(paper_id)

                if unique_id in existing_ids:
                    continue

                filename = (
                    paper_id.replace("/", "_") + ".pdf"
                )

                paper = {

                    "paper_id": paper_id,

                    "title": result.title,

                    "authors": [
                        author.name
                        for author in result.authors
                    ],

                    "abstract": result.summary,

                    "published": result.published.isoformat(),

                    "categories": result.categories,

                    "topic": topic,

                    "subtopic": subtopic,

                    "source_url": result.entry_id,

                    "pdf_url": result.pdf_url,

                    "pdf_file": filename
                }

                print(f"Downloading: {result.title}")
                

                # Save only successfully downloaded papers
                
                print(f"Downloading: {result.title}")

                try:
                    ensure_pdf(paper)

                except requests.exceptions.HTTPError as error:

                    status = error.response.status_code

                    print(f"Download failed: HTTP {status}")

                    if status in (403, 429):
                        print("Access restricted. Stopping collection.")
                        show_statistics(papers)
                        return

                    print("Skipping this paper.")
                    continue

                except (requests.exceptions.RequestException, ValueError) as error:

                    print(f"Download failed: {error}")
                    print("Skipping this paper.")
                    continue

                papers.append(paper)


                existing_ids.add(unique_id)

                count += 1

                save_metadata(papers)

                print(
                    f"Saved {count}/{PAPERS_PER_SUBTOPIC}"
                )

                print(f"Total papers: {len(papers)}")

            if count < PAPERS_PER_SUBTOPIC:
                print(
                    f"Warning: Only {count} papers "
                    f"collected for {subtopic}."
                )

    show_statistics(papers)


def show_statistics(papers):

    counts = Counter(
        paper["topic"]
        for paper in papers
    )

    print("\n" + "=" * 50)
    print("FINAL CORPUS STATISTICS")
    print("=" * 50)

    for topic in TOPICS:
        print(f"{topic}: {counts[topic]} papers")

    print(f"\nTotal research papers: {len(papers)}")
    print(f"Metadata saved to: {METADATA_PATH}")


if __name__ == "__main__":
    collect_corpus()
