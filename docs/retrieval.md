# Retrieval Engineering — `researchpilot.retrieval`

Owner: Member 2 (embeddings, vector search, retrieval feedback and retry loops, retrieval tests, data pipeline) · Branch: `feature/retrieval`

Milestone 1: semantic search over the finalized 162-paper corpus (15,495 chunks; LLM / RAG / Agentic AI), returning passages with complete source metadata (paper ID, title, pages, domain).

## Layout

```
src/researchpilot/retrieval/
  config.py        RetrievalConfig (defaults, RP_* env vars, expected corpus shape)
  schema.py        Chunk, RetrievedPassage, field aliases, domain normalisation
  loader.py        read .jsonl/.json/.parquet/.csv -> normalise -> validate
  embedder.py      Sentence-Transformers wrapper (+ offline HashingEmbedder for CI)
  vector_store.py  persistent ChromaDB (cosine) + index manifest + resumable indexing
  retriever.py     SemanticRetriever.search / search_batch (top-k, domain/paper filters)
  evaluation.py    Recall@k, Precision@k, Hit@k, MRR, per-domain report, smoke-set generator
  graph.py         LangGraph retrieval feedback + bounded retry loop (RetrievalState, nodes, RRF fusion)
  cli.py           python -m researchpilot.retrieval <command>
tests/retrieval/   pytest suite (no model download needed)
eval/gold_queries.jsonl   30 draft gold queries (10 per domain), to be labelled
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-retrieval.txt
export PYTHONPATH=src                                   # Windows PowerShell: $env:PYTHONPATH="src"
export RP_CHUNKS_PATH=data/processed/retrieval_chunks.json   # default; only needed if it moves
```

## Pipeline

```bash
# 1. Load + validate (fails if not 15,495 chunks / 162 papers / 3 domains, duplicate IDs, missing pages...)
python -m researchpilot.retrieval validate

# 2. Embed + build the persistent ChromaDB index  (data/vector_store/chroma)
python -m researchpilot.retrieval index            # resumable; add --rebuild to start over
python -m researchpilot.retrieval index --limit 500 # quick trial run

# 3. Search
python -m researchpilot.retrieval search "How does Self-RAG decide when to retrieve?" -k 5
python -m researchpilot.retrieval search "tool-using agents" -k 10 --domain "Agentic AI" --json

# 3b. Search with the LangGraph feedback + bounded retry loop
python -m researchpilot.retrieval ask "How does Self-RAG decide when to retrieve?" -k 5 --domain RAG

# 4. Evaluate
python -m researchpilot.retrieval make-smoke-eval                      # automatic sanity check
python -m researchpilot.retrieval evaluate --eval-set eval/smoke_queries.jsonl
python -m researchpilot.retrieval label-sheet                          # gold candidates -> CSV
#   ...mark relevant=1 in eval/labeling/gold_candidates.csv...
python -m researchpilot.retrieval apply-labels
python -m researchpilot.retrieval evaluate --eval-set eval/gold_queries.jsonl --out eval/results/bge-small
python -m researchpilot.retrieval evaluate --eval-set eval/gold_queries.jsonl --graph --out eval/results/bge-small-graph
```

If the dataset uses different column names, the loader auto-detects common ones (`text`/`content`/`page_content`, `paper_id`/`doc_id`, `page`/`page_number`, nested `metadata` dicts, `pages: [3, 4]`...). Otherwise map them explicitly:
`--field-map text=body paper_id=arxiv page_start=pg`.

## Python API

```python
from researchpilot.retrieval import RetrievalConfig, SemanticRetriever

retriever = SemanticRetriever.from_config(RetrievalConfig.from_env())
for p in retriever.search("query rewriting for retrieval", top_k=5, domain="RAG"):
    print(p.rank, f"{p.score:.3f}", p.citation())   # Title [paper_id], p. 7
    p.to_dict()  # chunk_id, paper_id, title, text, page_start, page_end, pages, domain, score, citation, metadata
```

## Design decisions

| Decision | Why |
|---|---|
| Default model `BAAI/bge-small-en-v1.5` (384-d) | Strong retrieval quality for its size, 512-token window (MiniLM truncates at 256), fast on CPU. Compare against `BAAI/bge-base-en-v1.5`, `intfloat/e5-base-v2` and `all-mpnet-base-v2` with `--model X --collection chunks_X`. |
| Query/passage prefixes chosen per model family | BGE/E5/Nomic were trained with instructions; leaving them out costs recall. |
| Embed `title + text`, store raw `text` | The title gives each chunk paper-level context; the citation text stays clean. |
| Cosine distance, L2-normalised vectors | `score = 1 - distance` is a true cosine similarity in [−1, 1]. |
| Our own embeddings, never Chroma's default | One model for indexing and querying. `index_manifest.json` records the model, and a mismatch raises `IndexMismatchError`. |
| Resumable upserts keyed by `chunk_id` | An interrupted build continues where it stopped. Re-indexing is idempotent. |
| Strict validation by default | The dataset is finalized, so a count mismatch means the wrong file. Use `--no-strict` to downgrade it to a warning. |

## Evaluation protocol

* **Metrics:** Recall@5, Precision@5 and MRR are the headline numbers. Hit@k and cut-offs 1/3/10 are also reported, all macro-averaged over queries and broken down by domain. MRR is computed over the retrieval depth (MRR@10).
* **Relevance levels:** chunk-level when `relevant_chunk_ids` is labelled, otherwise paper-level. Paper-level Recall@k counts distinct relevant papers. Report which level you used.
* **Smoke set** (`make-smoke-eval`): known-item sentence queries plus title queries. It checks that the pipeline is wired correctly (known-item Recall@5 should be well above 0.8 with a real model). It is **not** a benchmark.
* **Gold set** (`eval/gold_queries.jsonl`): 30 draft questions, 10 per domain. Candidates are pooled from global and domain-filtered top-10 runs (`label-sheet`) and judged by a person. Ideally two teammates label each query and disagreements are resolved. Extend the set to 50+ queries if time allows.
* **Saved outputs:** `eval/results/<run>/summary.json`, `per_query.jsonl` and `report.txt`. Paste the summary table into the PR.

## LangGraph: retrieval feedback and bounded retry (`graph.py`)

```
START → retrieve → evaluate_retrieval ──sufficient / retries exhausted──→ finalize_retrieval → END
            ▲               │
            └── rewrite_query ◄── insufficient and retry_count < max_retries
```

* **evaluate_retrieval** grades each attempt as `sufficient`, `partial` or `insufficient`. It uses the top-1 cosine score and the share of question keywords that appear in the top 3 passages. Thresholds are `RP_SUFFICIENT_SCORE` and `RP_PARTIAL_SCORE`; calibrate them on the gold set.
* **rewrite_query** calls Member 1's query transformer (see the contract below). If none is supplied, or it fails or repeats an earlier query, a rule-based fallback is used and the error is recorded in `errors`. On the last retry, the domain filter is dropped.
* **Bounded retry:** `max_retries` (default 2) caps the rewrites at that many, so there are at most 3 retrieval attempts.
* **finalize_retrieval** fuses all attempts with Reciprocal Rank Fusion. The original query weighs as much as all the rewrites combined.

## Integration contracts

**Member 1: query transformation and graph integration**

```python
def transform_query(question: str, previous_query: str, feedback: str) -> str: ...
# feedback example: "top1=0.512 mean@3=0.498 coverage=40%; missing terms: self-rag, critique"

from researchpilot.retrieval import RetrievalNodes, add_retrieval_nodes, get_retriever, RetrievalConfig
cfg = RetrievalConfig.from_env()
nodes = RetrievalNodes.from_config(get_retriever(cfg), cfg, transformer=transform_query)
entry = add_retrieval_nodes(builder, nodes, next_node="generate")   # inside the main StateGraph
builder.add_edge("route_query", entry)
```
The shared `ResearchState` must include the fields of `RetrievalState` (see `docs/research_state_proposal.md`).

**Member 3: grounded generation and citations.** Read `state["retrieved_passages"]`, a ranked list of dicts:
`rank, chunk_id, paper_id, title, text, page_start, page_end, pages, domain, score, citation, metadata`.
Use `citation` (for example `Title [paper_id], p. 7`) or the individual fields for evidence display.

**API:** call `get_retriever()` once per process. It caches the embedding model and the Chroma client.

## Tests

`pytest tests/retrieval -q` runs 52 tests offline, using a hashing embedder and no model download:
* `test_loader.py`: formats, field aliases, wrapped JSON, validation errors
* `test_index_and_search.py`: persistence, metadata, top-k, filters, resume, model-mismatch guard
* `test_evaluation.py`: metric formulas, end-to-end evaluation, CLI, labelling round-trip
* `test_graph_retry.py`: grading, bounded retry (0–3), the transformer hook and its failure fallback, domain widening, RRF fusion, wiring into a parent graph, and an end-to-end run on Chroma

## Not in this milestone

* LoRA/QLoRA fine-tuning (Member 2, PEFT phase) uses Member 1's training dataset. Member 3 handles adapter integration.
