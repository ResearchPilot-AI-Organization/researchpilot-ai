# ResearchPilot AI

Evidence-grounded scientific question answering for large language models (LLMs), retrieval-augmented generation (RAG), and agentic AI. ResearchPilot combines a curated arXiv corpus, semantic retrieval, conditional query transformation, hybrid answer verification, bounded revision and human approval. The interface exposes citations, evidence, workflow traces and experimental comparisons.

**Repository:** https://github.com/ResearchPilot-AI-Organization/researchpilot-ai

> Integration note: this README draft is based on the supplied documentation and observed runs. Review it against the final merged repository, preserve existing licensing and attribution, and confirm the dataset download location before publishing.

## Architecture

```mermaid
flowchart TD
    U[Researcher / reviewer] <--> UI[React + TypeScript workspaces]
    UI <--> API[FastAPI and event stream]
    API <--> O[UI runner and LangGraph orchestrator]
    AR[arXiv PDFs] --> C[Extract, chunk, validate]
    C --> VE[BGE embeddings + Chroma index]
    O <--> R[Agentic retrieval and query transformation]
    VE <--> R
    O <--> V[Generation, citations, verification, revision]
    M[Qwen2.5-3B-Instruct + optional QLoRA] <--> V
    O --> L[Saved traces and evaluation records]
```

### Verified research workflow

```mermaid
flowchart TD
    Q[Question] --> ROUTE{Intent}
    ROUTE -->|general| G[General response]
    ROUTE -->|out of scope| X[Scope response]
    ROUTE -->|ambiguous| C[Clarification interrupt]
    C -->|resume| ROUTE
    ROUTE -->|research| R[Retrieve and grade]
    R -->|weak, budget remains| W[Rewrite query]
    W --> R
    R -->|insufficient, stop| B[Abstain / withhold]
    R -->|usable| A[Generate and resolve citations]
    A --> V{Hybrid verification}
    V -->|fail, budget remains| REV[Automated revision]
    REV --> V
    V -->|error or exhausted| B
    V -->|pass| H[Human review interrupt]
    H -->|approve| F[Approved final answer]
    H -->|reject| B
    H -->|request changes, budget remains| HR[Human-feedback revision]
    HR --> V
    H -->|exhausted / blocked| B
```

These diagrams summarize the logical workflow rather than literal LangGraph node IDs. The traditional and agentic comparison modes do not run the verified human-approval workflow.

## Corpus and configuration

| Quantity | Reported value |
|---|---:|
| Papers | 162 |
| Domains / subtopics | 3 / 15 |
| Foundational papers | 12 |
| Pages | 3,271 |
| Retrieval chunks | 15,495 |
| Chunk size / overlap | 1,000 / 200 characters |

Default retrieval uses BAAI/bge-small-en-v1.5, ChromaDB, and top-k=5. The documented configuration allows up to 2 retrieval retries. The verification/review workflow tracks separate automated and human revision budgets. Relevant configuration and shared contracts are in `configs/retrieval.json` and `src/researchpilot/contracts.py`.

## Setup (macOS/Linux)

Use Python 3.11, sufficient memory for the local generator and access to the shared retrieval artifacts. Windows users should adapt activation and environment variable syntax.

```bash
git clone https://github.com/ResearchPilot-AI-Organization/researchpilot-ai.git
cd researchpilot-ai
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-retrieval.txt
python -m pip install -r requirements-generation.txt
python -m pip install -r requirements-ui.txt
export PYTHONPATH=src
```

### Data and index

Obtain the team's matching Chroma index export, or copy `data/processed/retrieval_chunks.json` from the shared corpus. Do not assume large PDFs, the dataset or the index are committed to Git.

With the processed dataset in place, build the index:

```bash
python -m researchpilot.retrieval index
python -m researchpilot.retrieval search "What is Self-RAG?" -k 5
```

For original ingestion reproduction see `docs/ingestion_and_query.md`. Re-downloading the corpus may change its contents.

### Run the application

```bash
unset RP_LLM_ADAPTER
python scripts/run_ui.py
```

Open http://127.0.0.1:8000. The compiled UI is served by Python. To rebuild after modifying the frontend:

```bash
cd frontend
npm ci
npm run build
cd ..
```

The platform includes the Research Studio, Agent Observatory, Evidence Explorer, Verification Inspector, Human Review and Evaluation Lab. See `docs/ui.md`. In-memory checkpoints do not survive a server restart; static exports replay recorded results but cannot perform local inference.

## Enable the trained QLoRA adapter

Download the archive from [GitHub release adapter-v1](https://github.com/ResearchPilot-AI-Organization/researchpilot-ai/releases/tag/adapter-v1). Extract it so that the directory `adapters/qwen2.5-3b-researchpilot/` contains `adapter_config.json` and `adapter_model.safetensors`. The base model is Qwen/Qwen2.5-3B-Instruct.

The local integration test used PEFT 0.22.0:

```bash
python -m pip install "peft==0.22.0"
mkdir -p adapters
unzip /path/to/qwen2.5-3b-researchpilot-adapter.zip -d adapters/
RP_LLM_ADAPTER=adapters/qwen2.5-3b-researchpilot python scripts/run_ui.py
```

Restart the server to switch back to base inference. Base Qwen remains the recommended default. Do not treat live in-UI model switching as implemented until its integration tests pass.

## Evaluation

The final standard comparison comprises 12 questions per pipeline. Scores below are recorded operational metrics, not proof of scientific correctness.

| Metric | Traditional RAG | Agentic RAG | Verified agentic RAG |
|---|---:|---:|---:|
| Citation coverage | 83.3% | 83.3% | 100% |
| Citation correctness (judge, 0–2) | 1.750 | 1.750 | 1.917 |
| Mean latency (s) | 8.681 | 8.470 | 14.004 |
| Answer revisions | 0 | 0 | 3 |

Base/PEFT evaluation: 12 standard and 29 hard questions per model; 82 outputs and zero execution errors.

| Metric | Standard base | Standard PEFT | Hard base | Hard PEFT |
|---|---:|---:|---:|---:|
| Citation coverage | 83.3% | 66.7% | 82.8% | 96.6% |
| Grounded rate (pipeline flag) | 83.3% | 66.7% | 72.4% | 41.4% |
| Abstention rate (pipeline flag) | 0% | 0% | 20.7% | 55.2% |
| Invalid citation markers | 0 | 0 | 0 | 2 |
| Mean latency (s) | 8.554 | 8.647 | 8.246 | 8.028 |

The adapter has mixed results. Greater citation coverage is not equivalent to higher scientific faithfulness. High abstention rates require an evidence-aware review. See `docs/peft_evaluation_report.md`. An independent repeat of the standard comparison is committed in `eval/results/peft_comparison/20261219T1137292995Z/` (scored with `scripts/score_peft_comparison.py`): grounded answers fell from 91.7% to 75.0% with the adapter, the same 16.7-point drop.

On the 29 hard questions, verification raised citation coverage of answered questions from 91.3% to 100% (14 automated revisions) at about twice the latency; see `docs/rag_pipeline_evaluation.md`, section 15.

**Evaluation page after a fresh clone.** The headline tables come from `docs/rag_pipeline_evaluation.md` and the base-versus-adapter results from `eval/results/peft_comparison/`. Question-by-question answers need the run folders written by `scripts/compare_rag_pipelines.py` (one per question set) to be committed under `eval/results/pipeline_comparison/`. Check what a clone shows with:

```bash
PYTHONPATH=src python scripts/check_evaluation_artifacts.py --tracked
```

**Verification diagnosis.** `scripts/diagnose_verification.py` reruns retrieval and the first draft for a set of questions (default: RAG and hallucination questions) and verifies each draft with the previous and the current verifier, recording every raw verifier reply.

## Tests

```bash
python -m pip check
PYTHONPATH=src python -m pytest tests/ -q
```

Original corpus tests require the original corpus and metadata. If unavailable, isolate runtime tests without modifying the suite:

```bash
PYTHONPATH=src python -m pytest tests/ -q \
  --ignore=tests/test_corpus.py --ignore=tests/test_ingestion.py
```

On the final integration branch the filtered run gives 302 passed and 2 skipped (Python 3.13); the CI selection passes on Python 3.11. `tests/integration/` drives the real web API, engine and graphs with a scripted model: all four routes, clarification and resume, approve, reject, requested changes, insufficient evidence, withheld answers and both model configurations. The 15 corpus and ingestion tests need the original corpus and metadata; confirm them against the real corpus before claiming a full pass.

## Team contributions

- **Member 1:** corpus ingestion, cleaning and chunking with quality checks, query transformation (`transform_query`), shared `ResearchState` and route contract, ingestion documentation and the PEFT dataset builder.
- **Member 2:** embeddings, ChromaDB index and retrieval, agentic retrieval loop, retrieval evaluation (gold and hard sets), main orchestration graph and routing, PEFT dataset build and handover, QLoRA training, adapter release and base-versus-adapter scoring, final integration checks.
- **Member 3 (Farida):** baseline generation, evidence prompts and citations, hybrid verification, answer revision, human review, comparative evaluations, adapter integration and the web platform.
- **Member 4:** no commits or pull requests in the repository history; confirm the role and contributions with the team before publication.

Contributions follow the project documentation and the repository's pull-request and file history.

## Limitations

The corpus is finite and PDF extraction can distort tables, equations and headers. Retrieval grading is heuristic; semantic verification can miss incompleteness or unsupported statements, and a verifier reply that stays unreadable after one retry withholds the answer. The model may copy evidence, produce weak citations or abstain excessively. Human approval is essential to the verified workflow, not a guarantee of truth. Live model switching and persistent cross-restart review checkpoints need final confirmation or future work.
