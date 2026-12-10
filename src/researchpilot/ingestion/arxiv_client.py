
import arxiv
import json
import time
import requests
import certifi

from pathlib import Path

# Project directories
ROOT_DIR = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)


# Download PDF securely
def download_pdf(url, pdf_path):

    response = requests.get(
        url,
        verify=certifi.where(),
        timeout=60,
        headers={"User-Agent": "ResearchPilotAI/1.0"}
    )

    response.raise_for_status()

    # Make sure the downloaded file is a PDF
    if not response.content.startswith(b"%PDF-"):
        raise ValueError("Downloaded content is not a PDF")

    pdf_path.write_bytes(response.content)


# Collect research papers
def collect_papers(query, max_results=5):

    client = arxiv.Client(
        page_size=10,
        delay_seconds=3,
        num_retries=3
    )

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []

    for result in client.results(search):

        paper_id = result.entry_id.split("/abs/")[-1]

        filename = paper_id.replace("/", "_") + ".pdf"
        pdf_path = RAW_DIR / filename

        print(f"\nProcessing: {result.title}")

        try:
            # Download missing or invalid PDFs
            if (
                not pdf_path.exists()
                or not pdf_path.read_bytes().startswith(b"%PDF-")
            ):
                time.sleep(3)
                download_pdf(result.pdf_url, pdf_path)

            metadata = {
                "paper_id": paper_id,
                "title": result.title,
                "authors": [
                    author.name for author in result.authors
                ],
                "abstract": result.summary,
                "published": result.published.isoformat(),
                "categories": result.categories,
                "source_url": result.entry_id,
                "pdf_url": result.pdf_url,
                "pdf_file": filename
            }

            papers.append(metadata)

            print(f"Saved: {filename}")

        except (requests.RequestException, ValueError, OSError) as error:

            print(f"Download failed: {error}")
            continue

    # Save metadata
    metadata_path = RAW_DIR / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            papers,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nSuccessfully collected {len(papers)} papers.")
    print(f"Files saved in: {RAW_DIR}")

    return papers


if __name__ == "__main__":

    collect_papers(
        query='all:"retrieval augmented generation"',
        max_results=5
    )
