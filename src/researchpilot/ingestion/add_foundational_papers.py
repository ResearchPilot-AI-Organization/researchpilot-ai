
import arxiv
import json
import re
import time
import shutil
import requests

from collections import Counter
from arxiv_client import RAW_DIR, download_pdf


ROOT_DIR = RAW_DIR.parent.parent

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

METADATA_PATH = RAW_DIR / "metadata.json"

BACKUP_DIR = ROOT_DIR / "data" / "versions" / "v1.0"


# Foundational research papers

FOUNDATIONAL_PAPERS = {

    "1706.03762": ("LLM", "Architecture"),

    "2005.14165": ("LLM", "Training"),

    "2203.02155": ("LLM", "Training"),

    "2106.09685": ("LLM", "PEFT"),

    "2305.14314": ("LLM", "PEFT"),

    "2307.03172": ("LLM", "Evaluation"),

    "2210.03629": (
        "Agentic AI", "Tool Use"
    ),

    "2303.11366": (
        "Agentic AI", "Self-Correction"
    ),

    "2005.11401": (
        "RAG", "RAG Foundations"
    ),

    "2004.04906": (
        "RAG", "Dense Retrieval"
    ),

    "2310.11511": (
        "RAG", "Advanced RAG"
    ),

    "2401.15884": (
        "RAG", "Advanced RAG"
    )
}


def canonical_id(paper_id):

    return re.sub(r"v\d+$", "", paper_id)


def load_papers():

    with open(
        METADATA_PATH, encoding="utf-8"
    ) as file:

        return json.load(file)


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


# Preserve the original 150-paper dataset

def backup_baseline(papers):

    if BACKUP_DIR.exists():

        print("Version 1.0 backup already exists.")
        return

    if len(papers) != 150:

        raise ValueError(
            "Expected 150 papers before creating backup."
        )

    temporary_dir = BACKUP_DIR.with_name(
        "v1.0.tmp"
    )

    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)

    temporary_dir.mkdir(parents=True)

    shutil.copy2(
        METADATA_PATH,
        temporary_dir / "metadata.json"
    )

    shutil.copytree(
        PROCESSED_DIR,
        temporary_dir / "processed"
    )

    temporary_dir.rename(BACKUP_DIR)

    print("Version 1.0 backup created.")


# Download foundational papers

def add_foundational_papers():

    papers = load_papers()

    backup_baseline(papers)

    existing_ids = {
        canonical_id(paper["paper_id"])
        for paper in papers
    }

    missing_ids = [
        paper_id
        for paper_id in FOUNDATIONAL_PAPERS
        if paper_id not in existing_ids
    ]

    print(f"\nExisting papers: {len(papers)}")

    print(
        f"Missing foundational papers: "
        f"{len(missing_ids)}"
    )

    if not missing_ids:

        print("All foundational papers already exist.")
        show_statistics(papers)
        return

    client = arxiv.Client(
        page_size=20,
        delay_seconds=15,
        num_retries=0
    )

    # Request all missing metadata together

    search = arxiv.Search(
        id_list=missing_ids,
        max_results=len(missing_ids)
    )

    try:

        results = list(client.results(search))

    except arxiv.HTTPError as error:

        print(f"arXiv API error: {error}")
        print("Progress preserved. Resume later.")
        return

    for result in results:

        paper_id = result.entry_id.split("/abs/")[-1]

        unique_id = canonical_id(paper_id)

        if unique_id in existing_ids:
            continue

        if unique_id not in FOUNDATIONAL_PAPERS:
            continue

        topic, subtopic = FOUNDATIONAL_PAPERS[
            unique_id
        ]

        filename = (
            paper_id.replace("/", "_") + ".pdf"
        )

        pdf_path = RAW_DIR / filename

        temporary_path = pdf_path.with_suffix(".part")

        print("\n" + "=" * 50)
        print(f"Downloading: {result.title}")
        print(f"Topic: {topic}")
        print(f"Subtopic: {subtopic}")

        try:

            valid_pdf = False

            if pdf_path.exists():

                with open(pdf_path, "rb") as file:

                    valid_pdf = (
                        file.read(5) == b"%PDF-"
                    )

            if not valid_pdf:

                time.sleep(10)

                url = result.pdf_url

                if url.startswith("http://"):

                    url = url.replace(
                        "http://", "https://", 1
                    )

                download_pdf(
                    url,
                    temporary_path
                )

                temporary_path.replace(pdf_path)

        except requests.HTTPError as error:

            status = error.response.status_code

            print(f"Download failed: HTTP {status}")

            if status in (403, 429, 503):

                print("Stopping collection safely.")
                show_statistics(papers)
                return

            continue

        except (
            requests.RequestException,
            ValueError,
            OSError
        ) as error:

            print(f"Download failed: {error}")
            continue

        finally:

            temporary_path.unlink(missing_ok=True)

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

            "pdf_file": filename,

            "foundational": True
        }

        papers.append(paper)

        existing_ids.add(unique_id)

        save_metadata(papers)

        print(f"Saved: {filename}")
        print(f"Total papers: {len(papers)}")

    show_statistics(papers)


# Display final collection statistics

def show_statistics(papers):

    counts = Counter(
        paper["topic"]
        for paper in papers
    )

    existing_ids = {
        canonical_id(paper["paper_id"])
        for paper in papers
    }

    foundational_count = sum(
        paper_id in existing_ids
        for paper_id in FOUNDATIONAL_PAPERS
    )

    print("\n" + "=" * 55)
    print("FOUNDATIONAL CORPUS STATISTICS")
    print("=" * 55)

    for topic, count in counts.items():

        print(f"{topic}: {count} papers")

    print(f"\nTotal papers: {len(papers)}")

    print(
        f"Foundational papers present: "
        f"{foundational_count}/"
        f"{len(FOUNDATIONAL_PAPERS)}"
    )

    print(
        f"New papers added to baseline: "
        f"{len(papers) - 150}"
    )

    missing = [
        paper_id
        for paper_id in FOUNDATIONAL_PAPERS
        if paper_id not in existing_ids
    ]

    print(f"Missing foundational IDs: {missing}")

    print(f"Baseline backup: {BACKUP_DIR}")


if __name__ == "__main__":

    add_foundational_papers()
