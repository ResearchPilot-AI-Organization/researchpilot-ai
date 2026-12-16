"""ResearchPilot retrieval layer (Member 2).

Data pipeline:   load_chunks -> SentenceTransformerEmbedder -> ChromaVectorStore
Search:          SemanticRetriever / get_retriever()
Evaluation:      evaluate(), Recall@k / Precision@k / MRR
LangGraph:       build_retrieval_graph(), add_retrieval_nodes(), RetrievalState
"""

from .config import CANONICAL_DOMAINS, RetrievalConfig
from .evaluation import EvalQuery, evaluate, load_eval_set
from .graph import (
    GraderConfig, GraphRetriever, QueryTransformer, RetrievalNodes, RetrievalState,
    add_retrieval_nodes, build_retrieval_graph, run_retrieval,
)
from .loader import DatasetValidationError, ValidationReport, load_chunks
from .retriever import SemanticRetriever, build_where, format_results, get_retriever
from .schema import Chunk, RetrievedPassage

__all__ = [
    "CANONICAL_DOMAINS", "Chunk", "DatasetValidationError", "EvalQuery", "GraderConfig", "GraphRetriever",
    "QueryTransformer", "RetrievalConfig", "RetrievalNodes", "RetrievalState", "RetrievedPassage",
    "SemanticRetriever", "ValidationReport", "add_retrieval_nodes", "build_retrieval_graph", "build_where",
    "evaluate", "format_results", "get_retriever", "load_chunks", "load_eval_set", "run_retrieval",
]
