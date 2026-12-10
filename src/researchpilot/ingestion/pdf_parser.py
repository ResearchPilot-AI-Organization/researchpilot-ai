
import json
import re

from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[3]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# Clean extracted text

def clean_text(text):

    # Replace invalid Unicode surrogate characters
    text = re.sub(r"[\ud800-\udfff]", "\uFFFD", text)

    # Remove null characters
    text = text.replace("\x00", "")

    # Remove unnecessary spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()



# Extract text and preserve metadata
def extract_documents():

    metadata_path = RAW_DIR / "metadata.json"

    with open(metadata_path, "r", encoding="utf-8") as file:
        papers = json.load(file)

    documents = []

    for paper in papers:

        pdf_path = RAW_DIR / paper["pdf_file"]

        if not pdf_path.exists():
            print(f"Missing PDF: {pdf_path.name}")
            continue

        print(f"\nExtracting: {paper['title']}")

        reader = PdfReader(pdf_path)
        extracted_pages = 0

        for page_number, page in enumerate(
            reader.pages, start=1
        ):

            text = page.extract_text() or ""
            text = clean_text(text)

            if not text:
                continue

            # Create LangChain Document
            document = Document(
                page_content=text,
                metadata={
                    "paper_id": paper["paper_id"],
                    "title": paper["title"],
                    "topic": paper["topic"],
                    "subtopic": paper["subtopic"],
                    "authors": paper["authors"],
                    "published": paper["published"],
                    "source_url": paper["source_url"],
                    "pdf_url": paper["pdf_url"],
                    "pdf_file": paper["pdf_file"],
                    "page": page_number,
                    "total_pages": len(reader.pages)
                }
            )

            documents.append(document)
            extracted_pages += 1

        print(f"Extracted {extracted_pages} pages.")

    return documents


# Save documents as JSON

def save_documents(documents):

    output_path = PROCESSED_DIR / "documents.json"
    temporary_path = PROCESSED_DIR / "documents.tmp"

    def sanitize(value):

        if isinstance(value, str):
            return re.sub(
                r"[\ud800-\udfff]",
                "\uFFFD",
                value
            )

        if isinstance(value, list):
            return [sanitize(item) for item in value]

        if isinstance(value, dict):
            return {
                key: sanitize(item)
                for key, item in value.items()
            }

        return value

    data = [
        {
            "page_content": sanitize(document.page_content),
            "metadata": sanitize(document.metadata)
        }
        for document in documents
    ]

    with open(
        temporary_path, "w", encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(output_path)

    print(f"\nTotal documents: {len(documents)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":

    documents = extract_documents()

    save_documents(documents)

    print("\nPDF extraction completed successfully!")
