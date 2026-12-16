"""LangGraph retrieval feedback and bounded retry loop (Member 2).

    START → retrieve → evaluate_retrieval ──sufficient / retries exhausted──→ finalize_retrieval → END
                ▲               │
                └── rewrite_query ◄── insufficient and retry_count < max_retries

* ``evaluate_retrieval`` grades each attempt (sufficient / partial / insufficient) from the
  top-1 similarity and the share of question keywords covered by the top passages.
* ``rewrite_query`` calls a pluggable **query transformer**. Query transformation is owned by
  Member 1: pass their function as ``transformer=``. Until then, or if it raises, a rule-based
  fallback is used.
* Retries are bounded by ``max_retries``. After any rewrite, ``finalize_retrieval`` fuses every
  attempt with Reciprocal Rank Fusion (the original query weighs as much as all rewrites), so
  rewrites add recall without discarding good first-pass hits.

Integration options:
  - standalone:     graph = build_retrieval_graph(retriever); run_retrieval(graph, "question")
  - in the main graph: add_retrieval_nodes(builder, RetrievalNodes(retriever), next_node="generate")

State fields are the retrieval part of the shared ResearchState (see docs/research_state_proposal.md).
Rename them there first if the team agrees on different names.
"""

from __future__ import annotations

import logging
import operator
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Optional, Sequence, TypedDict

from .config import RetrievalConfig
from .schema import RetrievedPassage

log = logging.getLogger(__name__)

# Member 1's query transformation plugs in here:
#   transform_query(question, previous_query, feedback) -> new query string
QueryTransformer = Callable[[str, str, str], str]

NODE_RETRIEVE = "retrieve"
NODE_EVALUATE = "evaluate_retrieval"
NODE_REWRITE = "rewrite_query"
NODE_FINALIZE = "finalize_retrieval"

GRADE_SUFFICIENT, GRADE_PARTIAL, GRADE_INSUFFICIENT = "sufficient", "partial", "insufficient"


class RetrievalState(TypedDict, total=False):
    # input
    question: str                                   # original question (never modified)
    top_k: int
    domain_filter: Optional[str]                    # "LLM" | "RAG" | "Agentic AI" | None
    max_retries: int
    # working fields
    current_query: str                              # query actually sent to the retriever
    retry_count: int
    query_history: Annotated[list[str], operator.add]
    attempts: Annotated[list[list[dict]], operator.add]
    # output
    retrieved_passages: list[dict]                  # RetrievedPassage.to_dict() items
    retrieval_grade: str
    retrieval_score: float
    retrieval_feedback: str
    errors: Annotated[list[str], operator.add]


# --------------------------------------------------------------------------- grading
_STOPWORDS = set("""a an the of to in on for and or with by from as at is are was were be been being how what why
which who whom when where does do did can could should would will may might this that these those it its
their there than then into about over under between using use used via vs versus your our we you they
explain describe compare difference differences role work works""".split())


def keywords(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()) if t not in _STOPWORDS and len(t) > 2]


@dataclass
class GraderConfig:
    sufficient_score: float = 0.70
    partial_score: float = 0.55
    min_term_coverage: float = 0.5

    @classmethod
    def from_config(cls, cfg: RetrievalConfig) -> "GraderConfig":
        return cls(cfg.sufficient_score, cfg.partial_score, cfg.min_term_coverage)


def mean_top_score(passages: Sequence[dict], n: int = 3) -> float:
    top = [p["score"] for p in passages[:n]]
    return sum(top) / len(top) if top else 0.0


def grade_passages(question: str, passages: Sequence[dict], grader: GraderConfig) -> tuple[str, float, str]:
    """Return (grade, top1_score, feedback)."""
    if not passages:
        return GRADE_INSUFFICIENT, 0.0, "no passages returned"
    top1 = float(passages[0]["score"])
    q_terms = set(keywords(question))
    blob = " ".join(f"{p.get('title', '')} {p.get('text', '')}".lower() for p in passages[:3])
    covered = {t for t in q_terms if t in blob}
    coverage = len(covered) / len(q_terms) if q_terms else 1.0
    if top1 >= grader.sufficient_score and coverage >= grader.min_term_coverage:
        grade = GRADE_SUFFICIENT
    elif top1 >= grader.partial_score:
        grade = GRADE_PARTIAL
    else:
        grade = GRADE_INSUFFICIENT
    missing = sorted(q_terms - covered)
    feedback = f"top1={top1:.3f} mean@3={mean_top_score(passages):.3f} coverage={coverage:.0%}"
    if missing:
        feedback += f"; missing terms: {', '.join(missing)}"
    return grade, round(top1, 4), feedback


# --------------------------------------------------------------------------- rewriting
def rule_based_transform(question: str, previous_query: str, feedback: str,
                         history: Sequence[str] = (), context_titles: Sequence[str] = ()) -> str:
    """Fallback query transformer (no LLM). Member 1's transformer replaces this."""
    q_terms = keywords(question)
    prf = [t for t, _ in Counter(keywords(" ".join(context_titles))).most_common(10) if t not in q_terms][:3]
    m = re.search(r"missing terms: (.*)$", feedback or "")
    missing = m.group(1).split(", ") if m else []
    candidates = [
        " ".join(dict.fromkeys(missing + q_terms)),   # keyword query, missing terms first
        " ".join(dict.fromkeys(q_terms + prf)),       # + pseudo-relevance feedback terms
        f"{question} {' '.join(prf)}".strip(),        # natural question + feedback terms
    ]
    for c in candidates:
        if c.strip() and c not in history and c != previous_query:
            return c
    return f"{question} research paper"


# --------------------------------------------------------------------------- fusion
def rrf_fuse(attempts: Sequence[Sequence[dict]], top_k: int, k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion; the first (original) attempt weighs as much as all rewrites together."""
    fused: dict[str, float] = defaultdict(float)
    best: dict[str, dict] = {}
    in_first: set[str] = set()
    first_weight = max(1, len(attempts) - 1)
    for i, passages in enumerate(attempts):
        w = first_weight if i == 0 else 1.0
        for p in passages:
            cid = p["chunk_id"]
            if i == 0:
                in_first.add(cid)
            fused[cid] += w / (k + p["rank"])
            if cid not in best or p["score"] > best[cid]["score"]:
                best[cid] = p
    ranked = sorted(fused, key=lambda c: (fused[c], c in in_first), reverse=True)[:top_k]
    return [{**best[c], "rank": r, "fusion_score": round(fused[c], 6)} for r, c in enumerate(ranked, 1)]


# --------------------------------------------------------------------------- nodes
class RetrievalNodes:
    """Node functions bound to a retriever. Each node reads/writes only RetrievalState keys."""

    def __init__(self, retriever, transformer: QueryTransformer | None = None,
                 grader: GraderConfig | None = None, default_top_k: int = 5, max_retries: int = 2):
        self.retriever = retriever
        self.transformer = transformer
        self.grader = grader or GraderConfig()
        self.default_top_k = default_top_k
        self.max_retries = max_retries

    @classmethod
    def from_config(cls, retriever, cfg: RetrievalConfig, transformer: QueryTransformer | None = None):
        return cls(retriever, transformer, GraderConfig.from_config(cfg), cfg.default_top_k, cfg.max_retries)

    def _max_retries(self, state: RetrievalState) -> int:
        return state.get("max_retries", self.max_retries)

    def retrieve(self, state: RetrievalState) -> dict[str, Any]:
        query = state.get("current_query") or state["question"]
        results = self.retriever.search(query, top_k=state.get("top_k") or self.default_top_k,
                                        domain=state.get("domain_filter"))
        passages = [p.to_dict() if isinstance(p, RetrievedPassage) else dict(p) for p in results]
        return {"current_query": query, "retrieved_passages": passages,
                "query_history": [query], "attempts": [passages]}

    def evaluate(self, state: RetrievalState) -> dict[str, Any]:
        grade, top1, feedback = grade_passages(state["question"], state.get("retrieved_passages", []), self.grader)
        return {"retrieval_grade": grade, "retrieval_score": top1, "retrieval_feedback": feedback}

    def rewrite(self, state: RetrievalState) -> dict[str, Any]:
        question = state["question"]
        previous = state.get("current_query", question)
        feedback = state.get("retrieval_feedback", "")
        history = state.get("query_history", [])
        update: dict[str, Any] = {"retry_count": state.get("retry_count", 0) + 1}
        new_query = None
        if self.transformer is not None:
            try:
                new_query = (self.transformer(question, previous, feedback) or "").strip()
            except Exception as exc:  # noqa: BLE001 - never let a rewrite failure kill the graph
                log.warning("query transformer failed: %s", exc)
                update["errors"] = [f"query transformer failed: {exc}"]
        if not new_query or new_query in history:
            titles = [p.get("title", "") for a in state.get("attempts", []) for p in a[:3]]
            new_query = rule_based_transform(question, previous, feedback, history, titles)
        update["current_query"] = new_query
        if update["retry_count"] >= self._max_retries(state) and state.get("domain_filter"):
            update["domain_filter"] = None   # last attempt: search the whole corpus
        return update

    def finalize(self, state: RetrievalState) -> dict[str, Any]:
        attempts = state.get("attempts", [])
        if len(attempts) <= 1:
            return {}
        return {"retrieved_passages": rrf_fuse(attempts, state.get("top_k") or self.default_top_k)}

    def route(self, state: RetrievalState) -> str:
        if state.get("retrieval_grade") == GRADE_SUFFICIENT:
            return NODE_FINALIZE
        if state.get("retry_count", 0) >= self._max_retries(state):
            return NODE_FINALIZE
        return NODE_REWRITE


# --------------------------------------------------------------------------- graph builders
def add_retrieval_nodes(builder, nodes: RetrievalNodes, next_node: str | None = None) -> str:
    """Wire the retrieval sub-flow into an existing StateGraph builder.

    Connect your own edge *into* "retrieve". The flow exits from "finalize_retrieval"
    to ``next_node`` (or END). Returns the entry node name.
    """
    from langgraph.graph import END

    builder.add_node(NODE_RETRIEVE, nodes.retrieve)
    builder.add_node(NODE_EVALUATE, nodes.evaluate)
    builder.add_node(NODE_REWRITE, nodes.rewrite)
    builder.add_node(NODE_FINALIZE, nodes.finalize)
    builder.add_edge(NODE_RETRIEVE, NODE_EVALUATE)
    builder.add_conditional_edges(NODE_EVALUATE, nodes.route, {NODE_REWRITE: NODE_REWRITE, NODE_FINALIZE: NODE_FINALIZE})
    builder.add_edge(NODE_REWRITE, NODE_RETRIEVE)
    builder.add_edge(NODE_FINALIZE, next_node or END)
    return NODE_RETRIEVE


def build_retrieval_graph(retriever, transformer: QueryTransformer | None = None,
                          cfg: RetrievalConfig | None = None, nodes: RetrievalNodes | None = None):
    """Compile the standalone retrieval feedback/retry graph."""
    from langgraph.graph import START, StateGraph

    cfg = cfg or RetrievalConfig()
    nodes = nodes or RetrievalNodes.from_config(retriever, cfg, transformer)
    builder = StateGraph(RetrievalState)
    builder.add_edge(START, add_retrieval_nodes(builder, nodes))
    return builder.compile()


def initial_state(question: str, top_k: int | None = None, domain: str | None = None,
                  max_retries: int | None = None) -> RetrievalState:
    state: RetrievalState = {"question": question, "retry_count": 0}
    if top_k is not None:
        state["top_k"] = top_k
    if domain is not None:
        state["domain_filter"] = domain
    if max_retries is not None:
        state["max_retries"] = max_retries
    return state


def run_retrieval(graph, question: str, top_k: int | None = None, domain: str | None = None,
                  max_retries: int | None = None) -> RetrievalState:
    return graph.invoke(initial_state(question, top_k, domain, max_retries))


# --------------------------------------------------------------------------- evaluation adapter
_PASSAGE_FIELDS = set(RetrievedPassage.__dataclass_fields__)


class GraphRetriever:
    """Makes the compiled graph look like a SemanticRetriever, so evaluation.evaluate() can
    compare single-shot search with the feedback/retry loop on the same eval set."""

    def __init__(self, graph, base_retriever, max_retries: int | None = None):
        self.graph = graph
        self.embedder = base_retriever.embedder
        self.max_retries = max_retries

    def search(self, query: str, top_k: int | None = None, **_: Any) -> list[RetrievedPassage]:
        out = run_retrieval(self.graph, query, top_k=top_k, max_retries=self.max_retries)
        return [RetrievedPassage(**{k: v for k, v in p.items() if k in _PASSAGE_FIELDS})
                for p in out.get("retrieved_passages", [])]

    def search_batch(self, queries: Sequence[str], top_k: int | None = None, **kw: Any) -> list[list[RetrievedPassage]]:
        return [self.search(q, top_k, **kw) for q in queries]
