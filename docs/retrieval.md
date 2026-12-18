# Retrieval & Agentic Workflow — `researchpilot.retrieval`

Owner: **Member 2** · Branch: `feature/retrieval`

Deliverables: a working agentic retrieval pipeline, the LangGraph workflow, and a retrieval evaluation report (`eval/results/RETRIEVAL_REPORT.md`).

## Layout

```
src/researchpilot/retrieval/
  config.py        RetrievalConfig: defaults < configs/retrieval.json < RP_* env < CLI flags
  schema.py        Chunk, RetrievedPassage (paper_id, title, pages, domain, score, citation)
  loader.py        load + validate data/processed/retrieval_chunks.json
  embedder.py      Sentence-Transformers wrapper (+ offline hashing embedder for tests)
  vector_store.py  persistent ChromaDB (cosine), resumable indexing, model-mismatch guard
  retriever.py     SemanticRetriever, get_retriever() (cached, for the API)
  graph.py         LangGraph workflow: assessment, conditional rewrite, bounded retry, evidence, generate
  evaluation.py    Recall@k, Precision@k, Hit@k, MRR (+ per domain), labelling helpers
  experiments.py   compare configurations -> finalized configs/retrieval.json
  benchmark.py     response times (cold start, search, agentic loop, per node)
  report.py        RETRIEVAL_REPORT.md
  cli.py           python -m researchpilot.retrieval <command>
tests/retrieval/   70 offline tests (retrieval, retry loop, workflow, hooks, experiments, report)
```

## Setup (Anaconda Prompt)

```bat
conda activate researchpilot
pip install -r requirements-retrieval.txt
set PYTHONPATH=src
pytest tests/retrieval -q
```

## Commands

| Command | What it does |
|---|---|
| `validate` | Checks the dataset: 15,495 chunks, 162 papers, 3 domains, IDs, pages |
| `index [--rebuild]` | Embeds the chunks and builds the persistent Chroma index |
| `search "q" -k 5 [--domain RAG]` | Single-shot semantic search |
| `ask "q" -k 5 [--generator mod:fn] [--policy abstain\|generate]` | Full agentic pipeline: evidence status, answer, timings |
| `label-sheet` / `apply-labels` | Builds the gold-set relevance labels |
| `evaluate --eval-set ... [--graph]` | Recall@5, Precision@5, MRR, for single-shot or the agentic loop |
| `experiment --models A B [--title both]` | Compares configurations and writes `configs/retrieval.json` |
| `benchmark` | Response times: cold start, search p50/p95, loop p50/p95, time per node |
| `report [--hard-set eval/hard_queries.jsonl]` | Writes `eval/results/RETRIEVAL_REPORT.md` (the evaluation report deliverable) |

## Finalizing the configuration

```bat
python -m researchpilot.retrieval experiment --models BAAI/bge-small-en-v1.5 BAAI/bge-base-en-v1.5
```
Each variant (model × title-in-embedding) is indexed into its own collection, evaluated on the gold set (or the smoke set if gold isn't labelled yet) and timed. The best variant is chosen by Recall@5, then MRR, then p95 latency. It is written to `configs/retrieval.json` together with grading thresholds calibrated on that model's scores. Every command and `get_retriever()` then pick up that file automatically. **Commit `configs/retrieval.json`.**

## The LangGraph workflow (`graph.py`)

```
START → retrieve → evaluate_retrieval ──sufficient / partial* / retries used up──→ finalize_retrieval → generate → END
            ▲               │
            └── rewrite_query ◄── insufficient and retry_count < max_retries
                                                   (* partial also retries if retry_on_partial=true)
```

| Checklist item | Implementation |
|---|---|
| Retrieval quality assessment | `evaluate_retrieval` grades sufficient/partial/insufficient from the top-1 cosine and question-keyword coverage, and explains the grade in `retrieval_feedback` |
| Conditional query rewriting and retries | `route`: only insufficient evidence is rewritten by default. `rewrite_query` calls Member 1's transformer, falls back to rules, and drops the domain filter on the last retry |
| Maximum retry limit | `max_retries` (default 2, so at most 3 retrieval attempts) |
| Insufficient-evidence handling | `finalize_retrieval` sets `evidence_status` (the best grade over all attempts) and `insufficient_evidence`. With policy `abstain`, the generator is skipped and `INSUFFICIENT_EVIDENCE_ANSWER` plus the best passages are returned. With `generate`, the generator is called with `insufficient_evidence=True` so it can hedge |
| Results from multiple attempts | Reciprocal Rank Fusion, with the original query weighted as much as all the rewrites combined |
| Response times | Each node appends `{"node", "ms"}` to `timings`. `summarize_timings(state)` totals them |

## Integration contracts

**Member 1: query transformation** (plug in without code changes)
```python
# their module, e.g. src/researchpilot/query/transform.py
def transform_query(question: str, previous_query: str, feedback: str) -> str: ...
```
```bat
set RP_QUERY_TRANSFORMER=researchpilot.query.transform:transform_query
```
Alternatively, put `"query_transformer": "researchpilot.query.transform:transform_query"` in `configs/retrieval.json`. If it raises or repeats an earlier query, the rule-based fallback is used and the error is recorded in `errors`.

**Member 1: graph integration and API**
```python
from researchpilot.retrieval import RetrievalConfig, RetrievalNodes, add_retrieval_nodes, get_retriever
cfg = RetrievalConfig.from_env()
entry = add_retrieval_nodes(builder, RetrievalNodes.from_config(get_retriever(cfg), cfg), next_node="generate")
builder.add_edge("route_query", entry)
```
The shared `ResearchState` must contain the `RetrievalState` fields (see `docs/research_state_proposal.md`).

**Member 3: generation layer (connected)**

`retrieval/generation.py` feeds the passages your agentic loop selected into Member 3's own generation chain (`retrieval/baseline.py`: numbered evidence, QA prompt, citation resolution, `INSUFFICIENT_EVIDENCE:` detection). Both pipelines therefore share the prompt, model and citation logic, and both return a `ResearchResponse` (`contracts.py`). **Only retrieval differs**, which is what the comparison has to isolate. A parity test checks this.

```python
from researchpilot.retrieval import RetrievalConfig, get_retriever
from researchpilot.intelligence.model_factory import build_chat_model
from researchpilot.retrieval.generation import answer_query_agentic
cfg = RetrievalConfig.from_env()
response, trace = answer_query_agentic("How does Self-RAG decide when to retrieve?",
                                       get_retriever(cfg), build_chat_model(), cfg, with_trace=True)
```

| Situation | Result |
|---|---|
| Evidence sufficient or partial | Member 3's chain answers; `pipeline="agentic_rag"` |
| Evidence still insufficient after the retries, policy `abstain` (default) | No LLM call; `insufficient_evidence=True`, `stop_reason="insufficient_retrieval"`, best evidence attached |
| Evidence insufficient, policy `generate` | Member 3's chain answers, and the model may answer `INSUFFICIENT_EVIDENCE:` itself |

Command line:
```bat
set RP_LLM_PROVIDER=fake
python -m researchpilot.retrieval ask "How does Self-RAG decide when to retrieve?" --llm
python scripts/run_agentic.py --compare eval/results/baseline_rag/<baseline_run_id>
```
In the first command, `fake` is a dry run; leave `RP_LLM_PROVIDER` unset to use the default Qwen2.5-3B. `run_agentic.py` uses the same questions and IDs as `run_baseline.py`, writes `eval/results/agentic_rag/<run_id>/`, and puts the side-by-side table in `comparison.md`.

**Generic generator hook** (any function with this signature):
```python
def generate(question: str, evidence: list[dict], evidence_context: str,
             insufficient_evidence: bool) -> dict:      # must return {"answer": str, ...anything else}
```
* `evidence`: ranked passage dicts: `rank, chunk_id, paper_id, title, text, page_start, page_end, pages, domain, score, citation, metadata`
* `evidence_context`: a ready-to-prompt block. Each `[n]` matches the passage `rank`:
  ```
  [1] Self-RAG: Learning to Retrieve, Generate, and Critique [2310.11511], p. 4
  <passage text>
  ```
* Plug it in with `RP_GENERATOR=researchpilot.generation.llm:generate`, or pass `generator=` to `build_agentic_pipeline`. The returned dict is stored in `state["generation"]`, and its `answer` in `state["answer"]`.
* Until it exists, `researchpilot.retrieval.graph:extractive_generator` stands in so the pipeline can be demonstrated end to end.

## Evaluation sets

| Set | File | Purpose |
|---|---|---|
| Gold | `eval/gold_queries.jsonl` | 30 questions (29 labelled; llm-06 has no relevant passage in the corpus). Headline numbers |
| Hard | `eval/hard_queries.jsonl` | 29 vague, abbreviated or keyword-only rewordings of the gold questions, with the same labels. Tests whether query rewriting recovers relevant passages |
| Smoke | generated | Known-item sentences; a sanity check only |

The report evaluates **single-shot**, the **agentic loop with the configured rewriter**, and, while `query_transformer` is unset but Member 1's module `researchpilot.graph.query_transform` is importable, **the agentic loop with Member 1's transformation**. That puts the two rewriters side by side on the gold and hard sets.

## Before committing

```bat
python scripts/check_workspace.py
```
This flags committing on `main`, being behind `origin/main`, teammates' files you've changed (including line-ending-only changes), and data, model, large or stray files. It exits with code 1 when something must be fixed.

## Sharing the index

```bat
python scripts/export_index.py
```
This writes `researchpilot_index.zip`, containing only the final collection plus the config and a README. Teammates unzip it into the repo root. Alternatively, they can rebuild with `python -m researchpilot.retrieval index`, which takes about 2 minutes.

## Full evaluation (one command)

```bat
python scripts/run_full_evaluation.py              # retrieval + Qwen generation (~30-60 min on a GPU)
python scripts/run_full_evaluation.py --skip-llm   # retrieval only (~3 min)
python scripts/run_full_evaluation.py --verify-only
```
This runs, in order:
1. The retrieval report with the configured loop, comparing single-shot, Member 1's transformation and the rule-based rewrite.
2. The same report with `retry_on_partial=true`.
3. Traditional vs agentic generation on **the same question file** for both pipelines (baseline questions, then hard questions), plus an extra agentic run with `retry_on_partial` if step 2 showed a gain.

It then verifies the outputs: the same question IDs on both sides, every question answered, no errors, unchanged question files, and complete reports. Finally it writes `eval/results/EVALUATION_SUMMARY.md` and `evaluation_manifest.json`.

## Evaluation report

```bat
python -m researchpilot.retrieval report
```
The report covers the final configuration, the corpus, effectiveness (single-shot vs the agentic loop, overall and per domain), workflow behaviour (retries, evidence status, insufficient-evidence rate), response times, the experiment table, and method notes. **Commit `eval/results/RETRIEVAL_REPORT.md`.**

Gold labels must exist first (`label-sheet` → mark relevant=1 in Excel → `apply-labels`). Without them, the report falls back to the automatic smoke set and says so.

## PEFT phase

LoRA/QLoRA fine-tuning of the generator is described in `docs/peft.md`.
