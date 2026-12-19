"""FastAPI application: JSON API, live event stream and the built React interface."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .evaluation import load_evaluation, load_questions
from .runner import Engine, Run, RunConflict

ROOT = Path(__file__).resolve().parents[3]
STATIC = Path(__file__).with_name("static")


class NewRun(BaseModel):
    question: str = Field(max_length=1000)
    pipeline: Literal["verified", "agentic", "traditional"] = "verified"
    model: Literal["base", "adapter"] = "base"


class Decision(BaseModel):
    action: Literal["approve", "reject", "request_changes"] | None = None
    feedback: str = Field(default="", max_length=2000)
    reply: str = Field(default="", max_length=1000)


def load_corpus(root: Path) -> list[dict[str, Any]]:
    """The indexed papers. The month comes from the arXiv identifier (YYMM.number)."""
    papers = json.loads((root / "docs/corpus_manifest.json").read_text(encoding="utf-8"))
    out = []
    for p in papers:
        m = re.match(r"(\d{2})(\d{2})\.", p["paper_id"])
        out.append({"id": p["paper_id"], "title": p["title"], "domain": p["topic"], "subtopic": p.get("subtopic"),
                    "url": p.get("source_url"), "month": f"20{m[1]}-{m[2]}" if m else None})
    return out


def create_app(engine: Engine | None = None, root: Path = ROOT) -> FastAPI:
    engine = engine or Engine(store=root / "eval/results")      # git-ignored folder

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if engine.phase == "starting":
            engine.load_in_background()      # the page opens immediately and shows loading progress
        yield

    app = FastAPI(title="ResearchPilot AI", lifespan=lifespan)
    corpus = load_corpus(root)

    def find(run_id: str) -> Run:
        run = engine.runs.get(run_id)
        if run is None:
            raise HTTPException(404, "This run was not found.")
        return run

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return engine.status()

    @app.get("/api/corpus")
    def papers() -> list[dict[str, Any]]:
        return corpus

    @app.get("/api/space")
    def space() -> dict[str, Any] | None:
        return engine.space.to_dict() if engine.space else None

    @app.get("/api/papers/{paper_id}")
    def paper(paper_id: str) -> dict[str, Any]:
        """A paper's indexed passages in page order, and its closest neighbours."""
        store = getattr(engine.retriever, "store", None)
        if store is None:
            raise HTTPException(409, "The paper index is still opening.")
        found = store.collection.get(where={"paper_id": paper_id}, include=["documents", "metadatas"])
        rows = [{"chunk_id": i, "text": d, "page": m.get("page_start")}
                for i, d, m in zip(found["ids"], found["documents"], found["metadatas"])]
        if not rows:
            raise HTTPException(404, "This paper is not in the index.")
        rows.sort(key=lambda r: (r["page"] or 0, [int(n) for n in re.findall(r"\d+", r["chunk_id"])]))
        return {"passages": rows, "related": engine.space.related(paper_id) if engine.space else []}

    @app.get("/api/search")
    def search(q: str = Query(min_length=2, max_length=500), domain: str | None = None) -> dict[str, Any]:
        try:
            return engine.search(q, domain=domain)
        except RunConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/evaluation")
    def evaluation() -> dict[str, Any]:
        return load_evaluation(root)

    @app.get("/api/evaluation/{name}")
    def evaluation_questions(name: Literal["standard", "hard"]) -> dict[str, Any]:
        return load_questions(root, name)

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        return [r.summary() for r in sorted(engine.runs.values(), key=lambda r: -r.created_at)]

    @app.post("/api/runs", status_code=201)
    def start_run(body: NewRun) -> dict[str, Any]:
        try:
            return engine.start(body.question, body.pipeline, body.model).summary()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RunConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/runs/{run_id}/resume")
    def resume_run(run_id: str, body: Decision) -> dict[str, Any]:
        try:
            return engine.resume(find(run_id), action=body.action, feedback=body.feedback, reply=body.reply).summary()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RunConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, request: Request) -> StreamingResponse:
        """Server-sent events. A reconnecting browser continues after the last event it received."""
        run = find(run_id)
        last = request.headers.get("last-event-id", "")
        position = int(last) + 1 if last.isdigit() else 0

        async def stream() -> AsyncIterator[str]:
            nonlocal position
            idle = 0
            while not await request.is_disconnected():
                finished = run.status in ("done", "error", "interrupted")
                while position < len(run.events):
                    event = run.events[position]
                    yield f"id: {event['seq']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                    position += 1
                    idle = 0
                if finished:
                    yield "event: end\ndata: {}\n\n"
                    return
                idle += 1
                if idle % 150 == 0:
                    yield ": waiting\n\n"
                await asyncio.sleep(0.1)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="interface")
    return app
