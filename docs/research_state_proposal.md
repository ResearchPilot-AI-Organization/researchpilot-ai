# Proposal: retrieval fields in the shared `ResearchState`

Status: **DRAFT for discussion.** These fields are implemented in `src/researchpilot/retrieval/graph.py` (`RetrievalState`). Renaming them later is a one-file change.
Author: Member 2 (Retrieval)

## What the retrieval nodes need

The planned retrieval subgraph:

```
retrieve ──► evaluate_retrieval ──(sufficient OR retries exhausted)──► [generation / next stage]
   ▲                │
   └── rewrite_query ◄──(insufficient AND retry_count < max_retries)
```

## Proposed fields

```python
from typing import Annotated, Literal, TypedDict
import operator

class RetrievedPassageDict(TypedDict):          # == RetrievedPassage.to_dict()
    rank: int
    chunk_id: str
    paper_id: str
    title: str
    text: str
    page_start: int | None
    page_end: int | None
    pages: str
    domain: str | None
    score: float
    citation: str
    metadata: dict

class ResearchState(TypedDict, total=False):
    # --- owned by orchestration / input --------------------------------
    question: str                                   # original user question (never mutated)

    # --- retrieval inputs ------------------------------------------------
    current_query: str                              # query actually sent to the retriever
    top_k: int                                      # default 5
    domain_filter: str | None                       # "LLM" | "RAG" | "Agentic AI" | None

    # --- retrieval outputs -----------------------------------------------
    retrieved_passages: list[RetrievedPassageDict]  # REPLACED on each retrieve (latest attempt)
    retrieval_grade: Literal["sufficient", "partial", "insufficient"]
    retrieval_score: float                          # top-1 cosine of the latest attempt
    retrieval_feedback: str                         # why it's insufficient; input to rewrite_query
    grade_history: Annotated[list[str], operator.add]
    evidence_status: Literal["sufficient", "partial", "insufficient"]   # best over all attempts
    insufficient_evidence: bool
    evidence_context: str                           # numbered, cited passages for Member 3's prompt
    answer: str                                     # filled by generate (Member 3)
    generation: dict
    timings: Annotated[list[dict], operator.add]    # [{"node": ..., "ms": ...}]

    # --- bounded retry -----------------------------------------------------
    query_history: Annotated[list[str], operator.add]  # appended, for tracing and dedup
    attempts: Annotated[list[list[RetrievedPassageDict]], operator.add]  # every attempt, fused at the end
    retry_count: int                                # incremented only by rewrite_query
    max_retries: int                                # default 2 (=> at most 3 retrieval attempts)

    # --- shared ------------------------------------------------------------
    errors: Annotated[list[str], operator.add]
```

## Node contracts (reads → writes)

| Node | Reads | Writes |
|---|---|---|
| `retrieve` | `current_query` (falls back to `question`), `top_k`, `domain_filter` | `current_query`, `retrieved_passages`, `query_history` (+1), `attempts` (+1) |
| `evaluate_retrieval` | `question`, `retrieved_passages` | `retrieval_grade`, `retrieval_score`, `retrieval_feedback` |
| `rewrite_query` | `question`, `current_query`, `retrieval_feedback`, `query_history`, `attempts` | `current_query`, `retry_count` (+1), possibly `domain_filter=None` and `errors` |
| `finalize_retrieval` | `attempts`, `top_k`, `grade_history` | `retrieved_passages` (RRF-fused when there was more than one attempt), `evidence_status`, `insufficient_evidence`, `evidence_context` |
| `generate` | `question`, `retrieved_passages`, `evidence_context`, `insufficient_evidence` | `answer`, `generation` (calls Member 3's generator, or abstains) |
| route (edge) | `retrieval_grade`, `retry_count`, `max_retries` | returns `"rewrite_query"` only for insufficient evidence (or partial, if `retry_on_partial`) |

Every node also appends to `timings`.

When retries are exhausted, the graph continues with the fused result rather than failing.

**Owned by Member 1 (query transformation):** `transform_query(question, previous_query, feedback) -> str`, passed as `transformer=`.

## Questions to settle together

1. **Field names.** Do `question`, `retrieved_passages` and `errors` already exist under other names in the shared state?
2. **Passage type.** Should passages be plain dicts, which are JSON-serialisable and checkpointer-friendly, or `RetrievedPassage` dataclasses? I propose dicts.
3. **Reducer on `retrieved_passages`.** I propose replacing them on each attempt. Should earlier attempts be accumulated so generation can use the union?
4. **Grader.** Options are an LLM judge, which model and cost depend on the generation stack; a score threshold, which is cheap and deterministic; or a hybrid. I propose a hybrid: a threshold first, then the LLM judge only on borderline cases.
5. **Defaults.** Is `max_retries = 2` and `top_k = 5` acceptable? Who sets `domain_filter`, the router or the user?
6. **Retriever injection.** Should the graph builder construct `SemanticRetriever` once and pass it into node factories, or should there be a global singleton? I propose injection.
