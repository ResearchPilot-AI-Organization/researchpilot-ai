import unittest
from types import SimpleNamespace
from researchpilot.graph.query_transform import transform_query, make_llm_transformer


class QueryTransformTests(unittest.TestCase):
    def test_expand_rag_and_focus_missing_terms(self):
        q = "How does RAG reduce hallucinations?"
        out = transform_query(q, q, "top1=0.400 mean@3=0.350 coverage=50%; missing terms: hallucinations")
        self.assertTrue(out.startswith("hallucinations "))
        self.assertIn("retrieval augmented generation", out)
        self.assertIn("context faithfulness", out)
        self.assertNotEqual(q, out)

    def test_compare_keeps_both_methods(self):
        q = "Compare Self-RAG and CRAG"
        out = transform_query(q, q, "no passages returned")
        self.assertIn(q, out)
        self.assertIn("corrective retrieval augmented generation", out)
        self.assertIn("comparative evaluation", out)

    def test_quantized_adapter(self):
        q = "How does QLoRA reduce memory use?"
        out = transform_query(q, q, "")
        self.assertIn("quantized low rank adaptation", out)
        self.assertNotIn("parameter efficient fine tuning", out)

    def test_second_query_is_distinct(self):
        q = "What is DPR?"
        first = transform_query(q, q, "")
        self.assertNotEqual(first, transform_query(q, first, ""))

    def test_unrelated_feedback_not_added(self):
        q = "What is LoRA?"
        out = transform_query(q, q, "missing terms: unrelated, lora")
        self.assertNotIn("unrelated", out)
        self.assertIn("low rank adaptation", out)

    def test_no_passages_and_no_acronym(self):
        q = "How does dense retrieval work?"
        self.assertTrue(transform_query(q, q, "no passages returned"))
        self.assertNotEqual(q, transform_query(q, q, "no passages returned"))

    def test_blank_question(self):
        with self.assertRaises(ValueError):
            transform_query(" ", "", "")

    def test_optional_llm_adapter(self):
        class FakeModel:
            def invoke(self, messages):
                self.messages = messages
                return SimpleNamespace(content="RAG factual grounding hallucination mitigation")
        m = FakeModel()
        out = make_llm_transformer(m)("What is RAG?", "What is RAG?", "missing terms: rag")
        self.assertEqual(out, "RAG factual grounding hallucination mitigation")
        self.assertIn("retrieval_feedback", m.messages[1][1])

    def test_bad_model_output_uses_baseline(self):
        class FakeModel:
            def invoke(self, messages):
                return SimpleNamespace(content="")
        q = "What is RAG?"
        self.assertEqual(make_llm_transformer(FakeModel())(q, q, ""), transform_query(q, q, ""))


if __name__ == "__main__":
    unittest.main()
