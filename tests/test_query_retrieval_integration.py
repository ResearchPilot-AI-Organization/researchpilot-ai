"""Run after merging Member 2's retrieval package and installing its requirements."""
import unittest
from typing import get_type_hints

try:
    from langgraph.graph import START, END, StateGraph
    from researchpilot.retrieval.graph import RetrievalState, RetrievalNodes, add_retrieval_nodes
    from researchpilot.contracts import ResearchState
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f"Retrieval dependencies are required: {exc}") from exc

from researchpilot.graph.query_transform import transform_query


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k=5, domain=None):
        self.calls.append(query)
        return []  # forces retries, without model or vector database access


class IntegrationTests(unittest.TestCase):
    def test_contract_preserves_retrieval_fields_and_reducers(self):
        retrieval = get_type_hints(RetrievalState, include_extras=True)
        shared = get_type_hints(ResearchState, include_extras=True)
        for key, annotation in retrieval.items():
            self.assertEqual(shared[key], annotation)

    def test_transformer_runs_inside_parent_graph(self):
        r = FakeRetriever()
        b = StateGraph(ResearchState)
        entry = add_retrieval_nodes(b, RetrievalNodes(r, transformer=transform_query))
        b.add_edge(START, entry)
        q = "How does RAG reduce hallucinations?"
        out = b.compile().invoke({"question": q, "max_retries": 2, "retry_count": 0})
        self.assertEqual(out["question"], q)
        self.assertEqual(out["retry_count"], 2)
        self.assertEqual(len(r.calls), 3)
        self.assertEqual(len(set(r.calls)), 3)
        self.assertEqual(out["query_history"], r.calls)
        self.assertIn("retrieval augmented generation", r.calls[1])


if __name__ == "__main__":
    unittest.main()
