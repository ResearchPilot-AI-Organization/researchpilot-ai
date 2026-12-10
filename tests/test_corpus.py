
import json
import re
import unittest

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


EXPECTED_TOPICS = {
    "LLM": [
        "Architecture",
        "Training",
        "PEFT",
        "Hallucinations",
        "Evaluation"
    ],
    "Agentic AI": [
        "Autonomous Agents",
        "Multi-Agent Systems",
        "Tool Use",
        "Planning",
        "Self-Correction"
    ],
    "RAG": [
        "RAG Foundations",
        "Dense Retrieval",
        "Advanced RAG",
        "Query Optimization",
        "RAG Evaluation"
    ]
}


def load_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


class TestCorpus(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.papers = load_json(
            RAW_DIR / "metadata.json"
        )

        cls.documents = load_json(
            PROCESSED_DIR / "documents.json"
        )

        cls.chunks = load_json(
            PROCESSED_DIR / "chunks.json"
        )

    # Test 1: Exactly 150 papers
    def test_total_papers(self):

        self.assertEqual(len(self.papers), 162)

    # Test 2: Balanced main topics
    def test_topic_distribution(self):

        counts = Counter(
            paper["topic"]
            for paper in self.papers
        )

        self.assertEqual(counts, {
            "LLM": 56,
            "Agentic AI": 52,
            "RAG": 54
        })

    # Test 3: Balanced subtopics
    def test_subtopic_distribution(self):
    
        counts = Counter(
            (paper["topic"], paper["subtopic"])
            for paper in self.papers
        )

        expected = {
            ("LLM", "Architecture"): 11,
            ("LLM", "Training"): 12,
            ("LLM", "PEFT"): 12,
            ("LLM", "Hallucinations"): 10,
            ("LLM", "Evaluation"): 11,

            ("Agentic AI", "Autonomous Agents"): 10,
            ("Agentic AI", "Multi-Agent Systems"): 10,
            ("Agentic AI", "Tool Use"): 11,
            ("Agentic AI", "Planning"): 10,
            ("Agentic AI", "Self-Correction"): 11,

            ("RAG", "RAG Foundations"): 11,
            ("RAG", "Dense Retrieval"): 11,
            ("RAG", "Advanced RAG"): 12,
            ("RAG", "Query Optimization"): 10,
            ("RAG", "RAG Evaluation"): 10
        }

        self.assertEqual(counts, expected)

    # Test 4: No duplicate papers or versions
    def test_no_duplicate_papers(self):

        ids = [
            re.sub(r"v\d+$", "", paper["paper_id"])
            for paper in self.papers
        ]

        self.assertEqual(len(ids), len(set(ids)))

    # Test 5: All PDFs exist
    def test_pdf_files(self):

        for paper in self.papers:

            path = RAW_DIR / paper["pdf_file"]

            self.assertTrue(path.exists(), str(path))

            with open(path, "rb") as file:
                self.assertEqual(file.read(5), b"%PDF-")

    # Test 6: All papers represented in chunks
    def test_chunk_coverage(self):

        expected = {
            paper["paper_id"]
            for paper in self.papers
        }

        actual = {
            chunk["metadata"]["paper_id"]
            for chunk in self.chunks
        }

        self.assertEqual(expected, actual)

    # Test 7: Correct topic metadata
    def test_chunk_topic_metadata(self):

        lookup = {
            paper["paper_id"]: paper
            for paper in self.papers
        }

        for chunk in self.chunks:

            metadata = chunk["metadata"]
            paper = lookup[metadata["paper_id"]]

            self.assertEqual(
                metadata["topic"],
                paper["topic"]
            )

            self.assertEqual(
                metadata["subtopic"],
                paper["subtopic"]
            )

    # Test 8: All extracted pages represented
    def test_page_coverage(self):

        expected = {
            (
                doc["metadata"]["paper_id"],
                doc["metadata"]["page"]
            )
            for doc in self.documents
        }

        actual = {
            (
                chunk["metadata"]["paper_id"],
                chunk["metadata"]["page"]
            )
            for chunk in self.chunks
        }

        self.assertEqual(expected, actual)

    def test_foundational_papers(self):
    
        required_ids = {
            "1706.03762",
            "2005.14165",
            "2203.02155",
            "2106.09685",
            "2305.14314",
            "2307.03172",
            "2210.03629",
            "2303.11366",
            "2005.11401",
            "2004.04906",
            "2310.11511",
            "2401.15884"
        }

        actual_ids = {
            re.sub(r"v\d+$", "", paper["paper_id"])
            for paper in self.papers
        }

        self.assertTrue(
            required_ids.issubset(actual_ids),
            f"Missing papers: {required_ids - actual_ids}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
