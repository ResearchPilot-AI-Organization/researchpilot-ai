
import json
import unittest

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


class TestIngestion(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        with open(
            RAW_DIR / "metadata.json",
            encoding="utf-8"
        ) as file:
            cls.papers = json.load(file)

        with open(
            PROCESSED_DIR / "documents.json",
            encoding="utf-8"
        ) as file:
            cls.documents = json.load(file)

        with open(
            PROCESSED_DIR / "chunks.json",
            encoding="utf-8"
        ) as file:
            cls.chunks = json.load(file)

    # Test 1: Research paper coverage
    def test_paper_coverage(self):

        expected = {
            paper["paper_id"]
            for paper in self.papers
        }

        actual = {
            chunk["metadata"]["paper_id"]
            for chunk in self.chunks
        }

        self.assertGreaterEqual(len(expected), 5)
        self.assertEqual(expected, actual)

    # Test 2: Empty chunks
    def test_no_empty_chunks(self):

        self.assertTrue(self.chunks)

        for chunk in self.chunks:
            self.assertTrue(
                chunk["page_content"].strip()
            )

    # Test 3: Chunk size
    def test_chunk_size(self):

        for chunk in self.chunks:
            self.assertLessEqual(
                len(chunk["page_content"]),
                1000
            )

    # Test 4: Unique IDs
    def test_unique_chunk_ids(self):

        ids = [
            chunk["metadata"]["chunk_id"]
            for chunk in self.chunks
        ]

        self.assertEqual(
            len(ids),
            len(set(ids))
        )

    # Test 5: Required metadata
    def test_metadata(self):

        required_fields = [
            "paper_id",
            "title",
            "authors",
            "published",
            "source_url",
            "pdf_url",
            "pdf_file",
            "page",
            "total_pages",
            "chunk_id",
            "chunk_number",
            "chunk_length",
            "start_index"
        ]

        for chunk in self.chunks:

            metadata = chunk["metadata"]

            for field in required_fields:
                self.assertIn(field, metadata)

            self.assertGreaterEqual(
                metadata["page"], 1
            )

            self.assertLessEqual(
                metadata["page"],
                metadata["total_pages"]
            )

            self.assertEqual(
                metadata["chunk_length"],
                len(chunk["page_content"])
            )

    # Test 6: Match original page
    def test_original_page_content(self):

        original_pages = {
            (
                doc["metadata"]["paper_id"],
                doc["metadata"]["page"]
            ): doc["page_content"]
            for doc in self.documents
        }

        for chunk in self.chunks:

            metadata = chunk["metadata"]

            key = (
                metadata["paper_id"],
                metadata["page"]
            )

            self.assertIn(key, original_pages)

            original_text = original_pages[key]
            start = metadata["start_index"]

            content = chunk["page_content"]

            self.assertGreaterEqual(start, 0)

            self.assertEqual(
                original_text[
                    start:start + len(content)
                ],
                content
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
