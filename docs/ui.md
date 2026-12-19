# ResearchPilot web platform

Owner: **Member 3**. One local address serves the API, the live event stream and the React interface.

## Run it

```bash
pip install -r requirements-ui.txt
python scripts/run_ui.py          # opens http://127.0.0.1:8000
```

Node.js is not needed to run the app: the built interface is committed in `src/researchpilot/ui/static`.
To change the interface, install Node.js, then run `npm install` and `npm run build` inside `frontend/`.

## Workspaces

| Workspace | What it shows |
|---|---|
| Landing page | What the project does, a replay of a recorded run, the published results, the architecture |
| Research Studio | Question, live route map, answer versions, numbered citations, evidence, review |
| Agent Observatory | Workflow replay, decision log, execution trace with each node's recorded output |
| Evidence Explorer | 3D paper map, live semantic search, paper library, related papers, indexed passages |
| Verification Inspector | Each check, word-level comparison between versions, citation coverage per sentence |
| Human Review | Queue of paused runs, decisions and their effect |
| Evaluation Lab | Three pipelines on 41 questions, question by question, plus base versus fine-tuned results |

## How it works

```mermaid
flowchart LR
  B[React workspaces] -- question or decision --> A[FastAPI server.py]
  A --> E[Engine runner.py]
  E --> O["Main LangGraph (graph/orchestrator.py)"]
  O -- "node events and interrupts" --> E
  E -- recorded events --> A
  A -- server-sent events --> B
  E --> S[(eval/results/ui_runs)]
```

| File | Purpose |
|---|---|
| `src/researchpilot/ui/runner.py` | Streams the graph, records every node start and finish, pauses, resumes and saves runs |
| `src/researchpilot/ui/space.py` | Builds the paper map from the ChromaDB embeddings |
| `src/researchpilot/ui/server.py` | API endpoints and the event stream |
| `src/researchpilot/ui/evaluation.py` | Reads the evaluation report and saved comparison runs |
| `frontend/src/run.ts` | Turns recorded events into stations, loops, counters, versions and explanations |
| `frontend/src/pages/` | The workspaces |
| `tests/ui/test_ui.py` | Tests with the real graphs and a scripted model |

**Nothing is simulated.** A station lights up only after LangGraph reports that its node started, and a replay
steps through the recorded events of a real run.

**Routing.** A verified run is the team's main graph. Routing rules decide most questions. The app passes the
local model as `router_llm`, so Qwen decides the questions the rules cannot.

**Pause and resume.** The graph calls `interrupt()` to ask for clarification or approval. The answer continues the
same checkpointed thread with `Command(resume=...)`. Checkpoints are in memory: finished runs can be reopened after
a restart, but a paused run cannot be continued.

**Paper map.** Each paper is the average of its passage embeddings, reduced to three dimensions with PCA. The screen
states how much variation this keeps. Related papers are ranked with the full vectors, not the 3D positions.

**One run at a time.** A single local model answers all questions. Paused runs do not block new ones.

**Comparison modes.** Traditional and agentic RAG skip routing, verification and review, so their answers are
labelled as not reviewed. The traditional pipeline is a LangChain chain, so its two real stages are timed directly.

## Questions for a demonstration

| Question | Path to expect |
|---|---|
| How does LoRA reduce the number of trainable parameters when fine-tuning a large language model? | Research, review, request a change |
| does RAG stop hallucinations | Search retry, two AI revisions, withheld |
| How does ReAct interleave reasoning traces and actions, and why does that help? | AI revision |
| tell me more | Clarification pause |
| hello | General |
| What is the weather in Cairo today? | Out of scope |

## Publish recorded runs

```bash
python scripts/export_site.py     # writes site/
```

`site/` is a static website that any static host can serve. Visitors can explore and replay finished runs, but cannot
ask new questions, because the model runs locally. Passages are cut to short excerpts.

## Fine-tuned model

The question box has a **Model** selector. The base model is always the default, because it gave more grounded answers
in our evaluation (`docs/peft_evaluation_report.md`).

To make the adapter selectable, install PEFT (`python -m pip install "peft==0.22.0"`) and extract release `adapter-v1`
into `adapters/qwen2.5-3b-researchpilot/`. Set `RP_LLM_ADAPTER` only if the folder is somewhere else. If something is
missing, the option is disabled and the page says why.

How the choice reaches the backend (`src/researchpilot/intelligence/model_switch.py`):

1. The browser sends `model: "base"` or `"adapter"` with the question.
2. The base weights are loaded once. Selecting the adapter attaches its LoRA layers the first time and then only turns
   them on or off, so no restart and no second copy of the model is needed.
3. The engine switches before every run and again before a paused run continues, so each run keeps its own model.
4. The run records which model is active by reading the state of the LoRA layers. The page shows that recorded value.

The selected model is used for every model step of the run: routing, writing, verification and revision.
`tests/test_model_switch.py` checks on a real small Qwen2 network that each choice gives exactly the same text as that
model loaded on its own.
