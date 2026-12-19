"""Runs the team's LangGraph workflow and records its real execution events.

Nothing here re-implements the pipeline. A verified run is the main orchestration graph
(``graph.orchestrator.build_research_assistant``): routing, clarification, the retrieval loop,
verification with automatic revision, and human approval.

``graph.stream(stream_mode=["tasks", "values"], subgraphs=True)`` reports every node start and
finish, so the interface only ever shows steps that were executed. A LangGraph ``interrupt``
pauses the run; ``Engine.resume`` continues the same checkpointed thread with ``Command(resume=...)``.

Finished runs are saved as JSON, so they can be reopened and replayed later.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from langgraph.types import Command

from researchpilot.graph.answer_verification import MAX_REVISIONS
from researchpilot.graph.orchestrator import build_research_assistant, initial_input
from researchpilot.intelligence.model_factory import DEFAULT_PROVIDER, build_chat_model, model_name
from researchpilot.intelligence.model_switch import ADAPTER, BASE, CHOICES, ModelSwitch
from researchpilot.retrieval.baseline import build_baseline_chain
from researchpilot.retrieval.config import RetrievalConfig
from researchpilot.retrieval.generation import build_agentic_rag, response_from_state
from researchpilot.retrieval.graph import initial_state

from .space import PaperSpace

log = logging.getLogger(__name__)

PIPELINES = ("verified", "agentic", "traditional")
MAX_HUMAN_REVISIONS = 2
MAX_CLARIFICATIONS = 1


class RunConflict(RuntimeError):
    """The request does not fit the run's current state."""


# --------------------------------------------------------------------------- one run
@dataclass
class Run:
    question: str
    pipeline: str
    id: str = field(default_factory=lambda: uuid4().hex[:12])
    status: str = "running"                 # running | paused | done | error | interrupted
    outcome: str | None = None              # approved | rejected | withheld | no_evidence | answered | direct | unclear
    events: list[dict[str, Any]] = field(default_factory=list)
    pause: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)
    model: str | None = BASE                # base | adapter; None for runs saved before the selector existed
    llm: Any = None
    # LangGraph thread of the paused workflow
    graph: Any = None
    config: dict[str, Any] = field(default_factory=dict)
    # processing time only: waiting for a person is not counted
    _worked: float = 0.0
    _segment: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def start_clock(self) -> None:
        self._segment = time.perf_counter()

    def stop_clock(self) -> None:
        if self._segment is not None:
            self._worked += time.perf_counter() - self._segment
            self._segment = None

    @property
    def elapsed_ms(self) -> float:
        live = time.perf_counter() - self._segment if self._segment is not None else 0.0
        return round((self._worked + live) * 1000, 1)

    def emit(self, type_: str, **data: Any) -> None:
        with self._lock:
            self.events.append({"seq": len(self.events), "type": type_, "elapsed_ms": self.elapsed_ms, **data})

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "question": self.question, "pipeline": self.pipeline, "status": self.status,
                "outcome": self.outcome, "model": self.model, "created_at": self.created_at, "elapsed_ms": self.elapsed_ms}


# --------------------------------------------------------------------------- event payloads
def _updates(result: Any) -> dict[str, Any]:
    """A node's state updates (older LangGraph versions report them as key/value pairs)."""
    if isinstance(result, dict):
        return result
    if isinstance(result, (list, tuple)):
        return {p[0]: p[1] for p in result if isinstance(p, (list, tuple)) and len(p) == 2}
    return {}


def _passage(p: dict[str, Any]) -> dict[str, Any]:
    return {k: p.get(k) for k in ("rank", "chunk_id", "paper_id", "title", "page_start", "page_end", "domain", "score")}


def describe(node: str, result: Any, nested: bool = False) -> dict[str, Any]:
    """The facts the interface shows for a finished node, taken from its own output."""
    u = _updates(result)
    if nested:                                           # inside the verification graph
        if node == "verify":
            v = u.get("verification") or {}
            return {k: v.get(k) for k in ("passed", "feedback", "rule_issues", "semantic_checked", "error", "abstained")}
        if node == "revise":
            response = u.get("response")
            return {"answer": getattr(response, "answer", None), "revision": u.get("revision_count"),
                    "error": u.get("revision_error")}
        return {"status": u.get("status")}
    if node == "route_query":
        return {"route": u.get("route"), "reason": u.get("route_reason"), "source": u.get("route_source")}
    if node == "clarify":
        return {"question": u.get("question"), "status": u.get("status")}
    if node == "retrieve":
        return {"query": u.get("current_query"), "passages": [_passage(p) for p in u.get("retrieved_passages", [])]}
    if node == "evaluate_retrieval":
        return {"grade": u.get("retrieval_grade"), "score": u.get("retrieval_score"),
                "feedback": u.get("retrieval_feedback")}
    if node == "rewrite_query":
        return {"query": u.get("current_query"), "retry": u.get("retry_count"), "errors": u.get("errors", [])}
    if node == "finalize_retrieval":
        return {"evidence_status": u.get("evidence_status"), "insufficient": u.get("insufficient_evidence"),
                "passages": [_passage(p) for p in u.get("retrieved_passages", [])]}
    if node == "generate":
        gen = u.get("generation") or {}
        return {"answer": u.get("answer", ""), "abstained": bool(gen.get("abstained")), "error": gen.get("error")}
    if node in ("answer_general", "decline"):
        return {"answer": (u.get("response") or {}).get("answer", "")}
    if node == "verify_answer":
        return {"status": u.get("verification_status"), "revisions": u.get("revision_count")}
    if node in ("human_review", "revise_with_feedback"):
        return {k: u[k] for k in ("review_status", "human_feedback", "human_revision_count", "revision_count",
                                  "revision_error") if u.get(k) not in (None, "")}
    return {k: u[k] for k in ("status",) if u.get(k)}


# --------------------------------------------------------------------------- engine
class Engine:
    """Owns the retriever, the language model and all runs of this server process.

    One local model serves every run, so runs execute one at a time. Each run keeps the model it was
    started with: the engine switches to it before every step, also when a paused run is resumed.
    """

    def __init__(self, retriever_factory: Callable[[RetrievalConfig], Any] | None = None,
                 llm_factory: Callable[[], Any] | None = None, cfg: RetrievalConfig | None = None,
                 store: Path | None = None, switch_factory: Callable[[Any], Any] = ModelSwitch):
        self.cfg = cfg or RetrievalConfig.from_env()
        self._retriever_factory = retriever_factory or self._default_retriever
        self._llm_factory = llm_factory or self._default_llm
        self._switch_factory = switch_factory
        self.models: Any = None              # ModelSwitch, once the language model is loaded
        self.store = store                   # folder for saved runs and the cached paper map
        self.space: PaperSpace | None = None
        self.retriever: Any = None
        self.llm: Any = None
        self.phase = "starting"              # starting | index | model | ready | error
        self.error: str | None = None
        self.runs: dict[str, Run] = {}
        self._busy = threading.Lock()
        self._admin = threading.Lock()
        self._load_saved()

    @staticmethod
    def _default_retriever(cfg: RetrievalConfig) -> Any:
        from researchpilot.retrieval import get_retriever
        return get_retriever(cfg)

    @staticmethod
    def _default_llm() -> Any:
        """Always load the base model. The adapter is attached only when someone selects it."""
        local = (os.getenv("RP_LLM_PROVIDER") or DEFAULT_PROVIDER).lower() == "huggingface"
        return build_chat_model(adapter_path="") if local else build_chat_model()

    # ----------------------------------------------------------------- loading
    def load(self) -> None:
        try:
            self.phase = "index"
            self.retriever = self._retriever_factory(self.cfg)
            self.space = PaperSpace.build(self.retriever, self.store)
            self.phase = "model"
            self.llm = self._llm_factory()
            self.models = self._switch_factory(self.llm)
            self.phase = "ready"
        except Exception as exc:  # noqa: BLE001 - reported by /api/status
            log.exception("could not load the research engine")
            self.error, self.phase = f"{type(exc).__name__}: {exc}", "error"

    def load_in_background(self) -> None:
        threading.Thread(target=self.load, name="researchpilot-load", daemon=True).start()

    def status(self) -> dict[str, Any]:
        adapter = os.getenv("RP_LLM_ADAPTER") or None
        return {"phase": self.phase, "error": self.error, "busy": self._busy.locked(),
                "model": model_name(self.llm) if self.llm is not None else None,
                "adapter": adapter.replace("\\", "/").rstrip("/").split("/")[-1] or None if adapter else None,
                "active_model": self.models.active() if self.models else BASE,
                "models": self.models.options() if self.models else [], "limits": self.limits()}

    def limits(self) -> dict[str, Any]:
        return {"search_retries": self.cfg.max_retries, "ai_revisions": MAX_REVISIONS,
                "human_revisions": MAX_HUMAN_REVISIONS, "clarifications": MAX_CLARIFICATIONS,
                "partial_score": self.cfg.partial_score,
                "sufficient_score": self.cfg.sufficient_score, "min_term_coverage": self.cfg.min_term_coverage,
                "top_k": self.cfg.default_top_k}

    # ----------------------------------------------------------------- public actions
    def start(self, question: str, pipeline: str = "verified", model: str = BASE) -> Run:
        question = " ".join(question.split())
        if not question:
            raise ValueError("Enter a research question.")
        if pipeline not in PIPELINES:
            raise ValueError(f"Unknown pipeline '{pipeline}'.")
        if model not in CHOICES:
            raise ValueError(f"Unknown model '{model}'.")
        if self.phase != "ready":
            raise RunConflict("The research engine is still loading.")
        if model == ADAPTER and (problem := self.models.problem()):
            raise RunConflict(f"The fine-tuned model is not available. {problem}")
        run = Run(question, pipeline, model=model)
        self._launch(run, lambda: self._begin(run))
        self.runs[run.id] = run
        return run

    def resume(self, run: Run, *, action: str | None = None, feedback: str = "", reply: str = "") -> Run:
        """Continue a paused run with a person's decision or clarification."""
        with self._admin:
            if run.status != "paused" or run.pause is None:
                raise RunConflict("This run is not waiting for a decision.")
            pause = run.pause
            if pause["kind"] == "clarification":
                if not reply.strip():
                    raise ValueError("Enter a clarification first.")
                value: Any = reply.strip()
                decision = {"action": "clarify", "feedback": value}
            else:
                feedback = feedback.strip()
                if action not in ("approve", "reject", "request_changes"):
                    raise ValueError("Choose approve, reject or request changes.")
                if action == "request_changes":
                    # The approval graph ends the run on empty feedback or an exhausted budget.
                    if not feedback:
                        raise ValueError("Describe what should change first.")
                    if pause["human_revisions"] >= MAX_HUMAN_REVISIONS:
                        raise RunConflict("Both change requests have been used. Approve or reject this draft.")
                value = decision = {"action": action, "feedback": feedback}
            self._launch(run, lambda: self._continue(run, pause["kind"], value, decision))
        return run

    def _launch(self, run: Run, work: Callable[[], None]) -> None:
        if not self._busy.acquire(timeout=1.0):   # a run that just paused is still letting go
            raise RunConflict("Another question is still running. Wait for it to finish or pause.")
        run.status = "running"

        def target() -> None:
            try:
                if not run.events:
                    run.emit("started", question=run.question, pipeline=run.pipeline, limits=self.limits(),
                             model=model_name(self.llm))
                run.llm = self.models.use(run.model)      # loading or switching is not counted as processing time
                run.emit("model", active=self.models.active(), name=model_name(self.llm),
                         adapter=self.models.adapter_name if run.model == ADAPTER else None)
                run.start_clock()
                work()
            except Exception as exc:  # noqa: BLE001 - shown to the user, the server keeps running
                log.exception("run %s failed", run.id)
                run.stop_clock()
                run.emit("error", message=f"{type(exc).__name__}: {exc}")
                run.status = "error"
            finally:
                run.stop_clock()
                self._busy.release()
                self._save(run)

        threading.Thread(target=target, name=f"run-{run.id}", daemon=True).start()

    # ----------------------------------------------------------------- workflow
    def _begin(self, run: Run) -> None:
        if run.pipeline == "traditional":
            response = self._traditional(run, run.question)
            self._complete(run, "no_evidence" if response.stop_reason == "no_evidence" else "answered",
                           response=response.model_dump(mode="json"))
        elif run.pipeline == "agentic":
            state = self._stream(run, build_agentic_rag(self.retriever, run.llm, self.cfg),
                                 initial_state(run.question, top_k=self.cfg.default_top_k))
            response = response_from_state(state, model=model_name(self.llm))
            self._complete(run, "no_evidence" if response.stop_reason == "insufficient_retrieval" else "answered",
                           response=response.model_dump(mode="json"))
        else:
            # Rules route most questions; the local model decides only the ones the rules cannot.
            run.graph = build_research_assistant(self.retriever, run.llm, self.cfg, router_llm=run.llm,
                                                 max_clarifications=MAX_CLARIFICATIONS, max_revisions=MAX_REVISIONS,
                                                 max_human_revisions=MAX_HUMAN_REVISIONS)
            run.config = {"configurable": {"thread_id": run.id}}
            self._stream(run, run.graph, initial_input(run.question, top_k=self.cfg.default_top_k), run.config)
            self._after_stream(run)

    def _continue(self, run: Run, kind: str, value: Any, decision: dict[str, Any]) -> None:
        run.pause = None
        run.emit("resumed", kind=kind, **decision)
        self._stream(run, run.graph, Command(resume=value), run.config)
        self._after_stream(run)

    def _after_stream(self, run: Run) -> None:
        """Read the checkpoint: the graph is either waiting for a person or finished."""
        snapshot = run.graph.get_state(run.config)
        values = snapshot.values
        counts = {"ai_revisions": values.get("revision_count", 0),
                  "human_revisions": values.get("human_revision_count", 0)}
        if snapshot.next:
            request = self._interrupt_value(snapshot) or {}
            if request.get("type") == "clarification":
                self._pause(run, {"kind": "clarification", "question": request.get("clarification_question", "")})
            else:
                self._pause(run, {"kind": "review", "response": values["response"], **counts})
            return
        status, final = values.get("status"), values.get("final_response")
        if status in ("answered_general", "out_of_scope"):
            self._complete(run, "direct", route=values.get("route"), answer=(final or {}).get("answer", ""))
        elif status in ("approved", "answered"):
            self._complete(run, status, response=final, **counts)
        elif status == "rejected":
            self._complete(run, "rejected", feedback=values.get("human_feedback", ""), **counts)
        elif status == "insufficient_retrieval":
            self._complete(run, "no_evidence", response=final, **counts)
        elif status == "needs_clarification":
            self._complete(run, "unclear")
        else:                                            # verification failed, or a revision could not be used
            self._complete(run, "withheld", reason=status, error=values.get("revision_error"), **counts)

    def _traditional(self, run: Run, question: str) -> Any:
        """The baseline is a LangChain chain, not a graph: time its two real stages."""
        engine = self

        class TracedRetriever:
            def search(self, query: str, top_k: int | None = None) -> Any:
                run.emit("node", node="retrieve", phase="start", nested=False)
                t0 = time.perf_counter()
                found = engine.retriever.search(query, top_k=top_k)
                rows = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in found]
                run.emit("node", node="retrieve", phase="end", nested=False,
                         ms=_ms(t0), data={"query": query, "passages": [_passage(p) for p in rows]})
                run.emit("node", node="generate", phase="start", nested=False)
                self.t1 = time.perf_counter()
                return found

        retriever = TracedRetriever()
        response = build_baseline_chain(retriever, run.llm, top_k=self.cfg.default_top_k).invoke({"query": question})
        run.emit("node", node="generate", phase="end", nested=False, ms=_ms(retriever.t1),
                 data={"answer": response.answer})
        return response

    # ----------------------------------------------------------------- streaming
    def _stream(self, run: Run, graph: Any, inputs: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run a compiled graph, record every node it executes, and return its final state."""
        final: dict[str, Any] = {}
        started: dict[str, float] = {}
        for namespace, mode, event in graph.stream(inputs, config, stream_mode=["tasks", "values"], subgraphs=True):
            nested = bool(namespace)                     # a node of the verification graph, inside another node
            if mode == "values":
                final = final if nested else event
                continue
            node, parent = event["name"], namespace[-1].split(":")[0] if nested else None
            if "result" not in event:
                started[event["id"]] = time.perf_counter()
                run.emit("node", node=node, phase="start", nested=nested, parent=parent)
                continue
            ms, result = _ms(started.get(event["id"], time.perf_counter())), event.get("result")
            data = describe(node, result, nested)
            if node == "retrieve" and self.space is not None:
                data["position"] = self.space.locate(self.retriever, data["query"])
            run.emit("node", node=node, phase="end", nested=nested, parent=parent, ms=ms,
                     interrupted=bool(event.get("interrupts")), data=data)
            draft = (_updates(result).get("generation") or {}).get("response") if node == "generate" else None
            if draft:
                run.emit("draft", response=draft)
        return final

    @staticmethod
    def _interrupt_value(snapshot: Any) -> Any:
        for task in snapshot.tasks:
            for item in task.interrupts:
                return item.value
        return None

    @staticmethod
    def _pause(run: Run, pause: dict[str, Any]) -> None:
        run.stop_clock()
        run.pause = pause
        run.status = "paused"                # before the event, so an instant reply is accepted
        run.emit("paused", **pause)

    @staticmethod
    def _complete(run: Run, outcome: str, **data: Any) -> None:
        run.stop_clock()
        run.outcome = outcome
        run.emit("completed", outcome=outcome, **data)
        run.status = "done"

    # ----------------------------------------------------------------- saved runs
    def _save(self, run: Run) -> None:
        if self.store is None:
            return
        try:
            folder = self.store / "ui_runs"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{run.id}.json").write_text(
                json.dumps({"run": run.summary(), "events": run.events}, ensure_ascii=False), encoding="utf-8")
        except (OSError, TypeError) as exc:              # saving must never break a run
            log.warning("could not save run %s: %s", run.id, exc)

    def _load_saved(self) -> None:
        if self.store is None:
            return
        for path in (self.store / "ui_runs").glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                info = data["run"]
                run = Run(info["question"], info["pipeline"], id=info["id"], status=info["status"],
                          outcome=info["outcome"], events=data["events"], created_at=info["created_at"],
                          model=info.get("model"))
                run._worked = info["elapsed_ms"] / 1000
                if run.status in ("running", "paused"):  # its LangGraph checkpoint lived in the old process
                    run.status = "interrupted"
                self.runs[run.id] = run
            except (OSError, ValueError, KeyError) as exc:
                log.warning("could not read saved run %s: %s", path.name, exc)

    # ----------------------------------------------------------------- direct evidence search
    def search(self, query: str, top_k: int = 12, domain: str | None = None) -> dict[str, Any]:
        """Plain semantic search for the evidence explorer. No language model is involved."""
        if self.retriever is None:
            raise RunConflict("The paper index is still opening.")
        if not self._busy.acquire(timeout=0.5):          # the embedder and the model share one device
            raise RunConflict("A question is running. Search again when it pauses or finishes.")
        try:
            t0 = time.perf_counter()
            found = self.retriever.search(query, top_k=top_k, domain=domain)
            ms = _ms(t0)
            position = self.space.locate(self.retriever, query) if self.space else None
        finally:
            self._busy.release()
        rows = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in found]
        return {"query": query, "ms": ms, "position": position,
                "passages": [{**_passage(p), "text": p.get("text", "")} for p in rows]}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)
