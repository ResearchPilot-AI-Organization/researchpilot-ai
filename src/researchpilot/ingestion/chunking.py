
import json

from pathlib import Path
from collections import Counter
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[3]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# Load extracted documents
def load_documents():

    input_path = PROCESSED_DIR / "documents.json"

    with open(input_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    documents = [
        Document(
            page_content=item["page_content"],
            metadata=item["metadata"]
        )
        for item in data
    ]

    if not documents:
        raise ValueError("No documents found in documents.json")

    print(f"Loaded {len(documents)} documents.")

    return documents


# Split documents into chunks
def create_chunks(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True
    )

    chunks = text_splitter.split_documents(documents)

    page_counters = Counter()

    # Add unique identifiers to each chunk
    for chunk in chunks:

        paper_id = chunk.metadata["paper_id"]
        page = chunk.metadata["page"]

        key = (paper_id, page)
        page_counters[key] += 1

        chunk_number = page_counters[key]

        chunk.metadata["chunk_id"] = (
            f"{paper_id}_p{page}_c{chunk_number}"
        )

        chunk.metadata["chunk_number"] = chunk_number
        chunk.metadata["chunk_length"] = len(
            chunk.page_content
        )

    print(f"Created {len(chunks)} chunks.")

    return chunks


# Save chunks as JSON
def save_chunks(chunks):

    output_path = PROCESSED_DIR / "chunks.json"

    data = [
        {
            "page_content": chunk.page_content,
            "metadata": chunk.metadata
        }
        for chunk in chunks
    ]

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Chunks saved to: {output_path}")


# Display chunking statistics
def show_statistics(documents, chunks):

    if not chunks:
        raise ValueError("No chunks were generated.")

    lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    papers = {
        chunk.metadata["paper_id"]
        for chunk in chunks
    }

    print("\n" + "=" * 45)
    print("CHUNKING STATISTICS")
    print("=" * 45)

    print(f"Total research papers: {len(papers)}")
    print(f"Total documents: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")

    print(f"Shortest chunk: {min(lengths)} characters")
    print(f"Longest chunk: {max(lengths)} characters")
    print(
        f"Average chunk length: "
        f"{sum(lengths) / len(lengths):.2f} characters"
    )

    print("\nSAMPLE CHUNK")
    print("-" * 45)

    sample = chunks[0]

    print(f"Chunk ID: {sample.metadata['chunk_id']}")
    print(f"Title: {sample.metadata['title']}")
    print(f"Page: {sample.metadata['page']}")
    print(f"Content:\n{sample.page_content[:500]}")

    print("=" * 45)


# Main execution
if __name__ == "__main__":

    documents = load_documents()

    chunks = create_chunks(documents)

    show_statistics(documents, chunks)

    save_chunks(chunks)

    print("\nChunking completed successfully!")
