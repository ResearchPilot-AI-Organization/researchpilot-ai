# Main orchestration graph

`src/researchpilot/graph/orchestrator.py` is the single LangGraph that runs the whole assistant. It connects the components the team already built and decides at run time which path a question takes. It doesn't reimplement any of them.

| Component | Owner | Used as |
|---|---|---|
| `ResearchState`, `Route`, `transform_query` | Member 1 | state base class, route labels, query rewriting inside the retrieval loop |
| Retrieval feedback/retry loop, evidence handoff | Member 2 | `add_retrieval_nodes`, `make_llm_generator`, `response_from_state` |
| Generation, verification and revision, human-feedback revision | Member 3 | `build_answer_verification_graph`, `revise_after_human_feedback`; the `human_review` pause uses the same payload and decisions as `graph/human_approval.py` |

## The graph

```mermaid
graph TD;
    __start__([<p>__start__</p>]):::first
    route_query(route_query)
    clarify(clarify)
    answer_general(answer_general)
    decline(decline)
    retrieve(retrieve)
    evaluate_retrieval(evaluate_retrieval)
    rewrite_query(rewrite_query)
    finalize_retrieval(finalize_retrieval)
    generate(generate)
    verify_answer(verify_answer)
    human_review(human_review)
    revise_with_feedback(revise_with_feedback)
    finish(finish)
    __end__([<p>__end__</p>]):::last
    __start__ --> route_query;
    answer_general --> finish;
    clarify -.-> finish;
    clarify -.-> route_query;
    decline --> finish;
    evaluate_retrieval -.-> finalize_retrieval;
    evaluate_retrieval -.-> rewrite_query;
    finalize_retrieval --> generate;
    generate --> verify_answer;
    human_review -.-> finish;
    human_review -.-> revise_with_feedback;
    retrieve --> evaluate_retrieval;
    revise_with_feedback -.-> finish;
    revise_with_feedback -.-> human_review;
    rewrite_query --> retrieve;
    route_query -.-> answer_general;
    route_query -.-> clarify;
    route_query -.-> decline;
    route_query -.-> retrieve;
    verify_answer -.-> finish;
    verify_answer -.-> human_review;
    finish --> __end__;
```

## How the path is chosen

| Decision point | Decides | Possible outcomes |
|---|---|---|
| `route_query` | what kind of question it is | `research` → retrieval · `general` → short answer, no retrieval · `ambiguous` → ask the user · `out_of_scope` → polite decline |
| `evaluate_retrieval` | whether the evidence is good enough | sufficient → generate · insufficient → `rewrite_query` and search again (at most `max_retries`) |
| `generate` | answer or abstain | insufficient evidence after all retries → standard abstention without calling the LLM |
| `verify_answer` | whether the answer is grounded | accepted → human review · failed → automatic revision (Member 3's loop, at most 2) → still failing → safe fallback answer, never shown for approval |
| `human_review` | the reviewer's decision | approve → released · reject → nothing released · request changes → `revise_with_feedback` → verified again → back to review (at most `max_human_revisions`) |
| `clarify` | the user's clarification | merged with the original question → routed again (at most `max_clarifications`; after that it searches anyway) |

**Routing** uses fast rules first: greetings and questions about the assistant, vague follow-ups ("tell me more"), clearly unrelated topics (weather, recipes, medical advice) and LLM/RAG/agentic-AI vocabulary. Only questions the rules can't decide go to the optional LLM router (`router_llm=`). Without one, they default to `research`, which is safe because the retrieval loop abstains when the corpus has nothing relevant. All 100 questions in the evaluation sets (baseline, gold, hard) take the research path; a test checks this.

## Final status

| `status` | Meaning | `final_response` |
|---|---|---|
| `approved` | verified and approved by the reviewer | the answer |
| `answered` | verified; approval switched off (`require_approval=False`) | the answer |
| `rejected` / `revision_limit_reached` / `revision_failed` / `invalid_decision` | reviewer said no, or the human revision budget ran out | `None` |
| `insufficient_retrieval` | no good evidence after the retry loop | abstention message |
| `verification_failed` | the answer could not be verified, even after revisions | "could not verify" message |
| `answered_general` / `out_of_scope` | non-research routes | short answer / decline |
| `needs_clarification` | vague question in non-interactive mode | `None`; the clarification question is in `clarification_question` |

`path` lists every step in order, for example
`route_query:research → retrieve:insufficient → rewrite_query → retrieve:sufficient → finalize_retrieval → generate → verify_answer:accepted → human_review:approved → finish`.

## Use it

```python
from researchpilot.graph.orchestrator import build_research_assistant, start, pending, resume, summarize
from researchpilot.intelligence.model_factory import build_chat_model
from researchpilot.retrieval import RetrievalConfig, get_retriever

cfg = RetrievalConfig.from_env()
graph = build_research_assistant(get_retriever(cfg), build_chat_model(), cfg)

result, config = start(graph, "How does Self-RAG decide when to retrieve?")
while (request := pending(result)):
    if request["type"] == "clarification":
        result = resume(graph, config, "the user's clarification")
    else:                                   # "research_answer_approval"
        result = resume(graph, config, {"action": "approve"})   # or reject / request_changes + feedback
print(summarize(result))
```

Options of `build_research_assistant`: `verifier_llm` (separate verification model, e.g. base Qwen while generation uses the PEFT adapter), `router_llm`, `transformer`, `require_approval` (default `True`), `interactive` (default `True`), `max_clarifications` (1), `max_revisions` (2), `max_human_revisions` (2), `checkpointer` (default in-memory; pass a persistent one to resume across processes).

## Command line

```bat
set PYTHONPATH=src
python scripts\run_research_assistant.py "How does Self-RAG decide when to retrieve?"
python scripts\run_research_assistant.py
python scripts\run_research_assistant.py --questions eval\baseline_questions.json
python scripts\run_research_assistant.py --provider fake --questions eval\baseline_questions.json
python scripts\run_research_assistant.py --draw
```

1. One question, interactive: asks you to approve, reject or request changes.
2. Prompt loop.
3. Batch: auto-approves, writes `eval/results/research_assistant/<run>/results.jsonl` and `summary.md`.
4. Wiring check without a model.
5. Prints this graph as Mermaid.

## Tests

`tests/orchestration/test_orchestrator.py` (35 tests, offline: stub retriever and a scripted model that plays generator, verifier, reviser and router) covers every route, the bounded retry, clarification and revision loops, approval/rejection/change requests, a separate verifier model, the router fallback, the batch runner and the graph drawing.

```bat
pytest tests/orchestration -q
```
