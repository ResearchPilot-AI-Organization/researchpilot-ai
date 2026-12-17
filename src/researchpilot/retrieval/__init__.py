"""ResearchPilot retrieval layer (Member 2).

Data pipeline:   load_chunks -> SentenceTransformerEmbedder -> ChromaVectorStore
Search:          SemanticRetriever / get_retriever()
Evaluation:      evaluate(), Recall@k / Precision@k / MRR
LangGraph:       build_agentic_pipeline(), build_retrieval_graph(), add_retrieval_nodes(), RetrievalState
Experiments:     experiments.run_experiments() -> configs/retrieval.json
Reporting:       benchmark.py (response times), report.build_report() -> RETRIEVAL_REPORT.md
"""

from .config import CANONICAL_DOMAINS, RetrievalConfig, load_callable
from .evaluation import EvalQuery, evaluate, load_eval_set
from .graph import (
    INSUFFICIENT_EVIDENCE_ANSWER, Generator, GraderConfig, GraphRetriever, QueryTransformer, RetrievalNodes,
    RetrievalState, add_retrieval_nodes, build_agentic_pipeline, build_retrieval_graph, extractive_generator,
    format_evidence, make_generate_node, run_retrieval, summarize_timings,
)
from .loader import DatasetValidationError, ValidationReport, load_chunks
from .retriever import SemanticRetriever, build_where, format_results, get_retriever
from .schema import Chunk, RetrievedPassage

__all__ = [
    "CANONICAL_DOMAINS", "Chunk", "DatasetValidationError", "EvalQuery", "GraderConfig", "GraphRetriever",
    "QueryTransformer", "RetrievalConfig", "RetrievalNodes", "RetrievalState", "RetrievedPassage",
    "SemanticRetriever", "ValidationReport", "add_retrieval_nodes", "build_retrieval_graph", "build_where",
    "evaluate", "format_results", "get_retriever", "load_chunks", "load_eval_set", "run_retrieval",
    "INSUFFICIENT_EVIDENCE_ANSWER", "Generator", "build_agentic_pipeline", "extractive_generator",
    "format_evidence", "load_callable", "make_generate_node", "summarize_timings",
]
