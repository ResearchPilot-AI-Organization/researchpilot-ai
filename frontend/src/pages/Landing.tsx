import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { Icon, Logo } from "../components/Icons";
import { MapKey, PaperMap } from "../components/PaperMap";
import { RouteMap } from "../components/RouteMap";
import { WORKSPACES } from "../components/Shell";
import { Skyline } from "../components/Skyline";
import { Topics } from "../components/Topics";
import { useLab, useRun } from "../lab";
import { buildView, explain, focusStation, runLabel } from "../run";
import type { Evaluation } from "../types";
import { ReplayBar, useProbes, useReplay } from "./Observatory";

export function Landing() {
  const { papers, space, runs } = useLab();
  // The most instructive real run: the one that looped the most.
  const recorded = runs.filter((r) => r.pipeline === "verified" && r.status !== "running" && r.outcome !== "direct");
  const passages = space?.points.reduce((n, p) => n + p.passages, 0) ?? 15495;
  return (
    <div className="landing">
      <header className="top deck"><a className="brand" href="#/"><Logo />ResearchPilot</a>
        <nav aria-label="Page"><button type="button" onClick={() => jump("how")}>How it works</button><button type="button" onClick={() => jump("labs")}>Workspaces</button><button type="button" onClick={() => jump("results")}>Results</button><button type="button" onClick={() => jump("system")}>Architecture</button></nav>
        <a className="btn human" href="#/studio">Open the lab</a></header>
      <section className="hero deck">
        <div className="hero-text">
          <h1>AI research, <span className="whole">cross-examined</span></h1>
          <p className="lead">Ask one question. ResearchPilot searches {papers.length || 162} papers, challenges its own draft, and waits for your verdict.</p>
          <Topics papers={papers} />
          <p className="hero-actions"><a className="btn human" href="#/studio">Ask a question</a><a className="btn ghost" href="#/evidence">Explore the papers</a></p>
        </div>
        <figure className="hero-map">
          {space ? <PaperMap space={space} papers={papers} onSelect={(p) => { location.hash = `#/evidence/${p}`; }} zoomable={false} /> : <Skyline papers={papers} />}
          {space && <figcaption><MapKey /><span>{space.points.length} papers and {passages.toLocaleString("en")} passages, placed by meaning</span></figcaption>}
        </figure>
      </section>
      <section className="band contrast" id="how">
        <h2>Traditional RAG answers once. ResearchPilot checks first.</h2>
        <div className="two">
          <div><h3>Traditional RAG</h3><ol className="plain-track"><li>Search</li><li>Write</li></ol><p>One search, one draft. If the passages are weak or a citation is missing, the answer goes out anyway.</p></div>
          <div className="ours"><h3>ResearchPilot</h3><ol className="plain-track"><li>Route</li><li className="loop">Search and grade</li><li className="loop">Write and verify</li><li className="you">Your review</li></ol><p>LangGraph decides the path while it runs. Weak evidence sends it back to search. A failed check sends the draft back for correction. Both loops are limited, and unverified answers are withheld.</p></div>
        </div>
      </section>
      <Recorded ids={recorded.map((r) => ({ id: r.id, question: r.question, label: runLabel(r) }))} />
      <section className="band" id="labs">
        <h2>Six workspaces, one recorded run</h2>
        <p className="band-lead">Every workspace reads the same events from the same LangGraph execution. Nothing is simulated.</p>
        <ul className="labs">{WORKSPACES.map((w) => <li key={w.page}><a href={`#/${w.page}`}><Icon name={w.page} /><span><b>{w.name}</b>{w.about}</span></a></li>)}</ul>
      </section>
      <Results />
      <section className="band" id="system">
        <h2>How it is built</h2>
        <ol className="layers">
          <li><b>Interface</b><span>React workspaces that draw only recorded events</span><small>TypeScript, SVG, Canvas</small></li>
          <li><b>Event server</b><span>Streams each node as it starts and finishes, saves runs, and resumes paused ones</span><small>FastAPI, server-sent events</small></li>
          <li className="core"><b>Orchestration graph</b><span>Routing, clarification, retrieval loop, verification loop and human approval, with checkpoints</span><small>LangGraph, LangChain</small></li>
          <li><b>Models and index</b><span>Writing, checking and embeddings all run on one laptop, with no paid API</span><small>Qwen2.5-3B, BGE-small, ChromaDB</small></li>
        </ol>
      </section>
      <footer className="deck foot"><Logo /><span>ResearchPilot AI, a university project on agentic retrieval-augmented generation</span><a className="btn human" href="#/studio">Open the lab</a></footer>
    </div>
  );
}

const jump = (id: string) => document.getElementById(id)?.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });

function Recorded({ ids }: { ids: { id: string; question: string; label: string }[] }) {
  const { papers, space } = useLab();
  const [pick, setPick] = useState<string>();
  const id = pick ?? ids[0]?.id;
  const { events } = useRun(id);
  const replay = useReplay(events.length, false);
  const view = useMemo(() => buildView(events.slice(0, replay.shown)), [events, replay.shown]);
  const lit = useMemo(() => new Map(view.passages.map((p) => [p.paper_id, p.rank])), [view.passages]);
  const probes = useProbes(view);
  if (!id || !events.length) return null;
  const detail = explain(view, focusStation(view));
  return (
    <section className="band deck recorded">
      <div className="recorded-head"><h2>Follow a real question through the system</h2>
        <label>Recorded run<select value={id} onChange={(e) => { setPick(e.target.value); replay.go(Infinity); }}>{ids.map((r) => <option key={r.id} value={r.id}>{r.question} ({r.label})</option>)}</select></label></div>
      <RouteMap view={view} selected={focusStation(view)} onSelect={() => { location.hash = `#/observatory/${id}`; }} />
      <ReplayBar replay={replay} total={events.length} time={view.elapsed} />
      <div className="recorded-body"><div aria-live="polite"><h3>{detail.title}</h3><p>{detail.why}</p><dl className="facts">{detail.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl><a className="btn ghost" href={`#/observatory/${id}`}>Open in the Observatory</a></div>
        {space && <PaperMap space={space} papers={papers} lit={lit} probes={probes} idleSpin={false} zoomable={false} />}</div>
    </section>
  );
}

function Results() {
  const [data, setData] = useState<Evaluation | null>(null);
  useEffect(() => { api.evaluation().then(setData).catch(() => setData(null)); }, []);
  const s = data?.sets.standard, h = data?.sets.hard;
  if (!s?.citation_coverage || !h?.citation_coverage) return null;
  return (
    <section className="band" id="results">
      <h2>Does the agentic workflow help? Yes for citations, at a cost in time</h2>
      <p className="band-lead">We asked three pipelines the same {s.questions[0] + h.questions[0]} questions, with the same model and the same papers.</p>
      <div className="proof">
        <div><h3>Answers with a valid citation</h3><Pair name="Standard questions" from={s.citation_coverage[0]} to={s.citation_coverage[2]} max={100} unit="%" /><Pair name="Harder questions" from={h.citation_coverage[0]} to={h.citation_coverage[2]} max={100} unit="%" /></div>
        <div><h3>Average time per answer</h3><Pair name="Standard questions" from={s.latency_s[0]} to={s.latency_s[2]} max={16} unit=" s" /><Pair name="Harder questions" from={h.latency_s[0]} to={h.latency_s[2]} max={16} unit=" s" /></div>
      </div>
      <p className="map-key dark"><span className="key"><i style={{ background: "#a3aac9" }} />Traditional RAG</span><span className="key"><i style={{ background: "var(--accent)" }} />ResearchPilot, verified</span></p>
      <p className="honest">We found no improvement in faithfulness, and on the harder questions three of the four automated quality scores fell slightly. <a href="#/evaluation">See every result</a></p>
    </section>
  );
}
function Pair({ name, from, to, max, unit }: { name: string; from: number; to: number; max: number; unit: string }) {
  return <div className="pair"><span>{name}</span><div className="plot"><i className="old" style={{ width: `${(from / max) * 100}%` }} /><i style={{ width: `${(to / max) * 100}%` }} /></div><div><b>{from.toFixed(1)}{unit}</b><b>{to.toFixed(1)}{unit}</b></div></div>;
}
