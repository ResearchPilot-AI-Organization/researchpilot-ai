import { useMemo, useState } from "react";
import { SNAPSHOT } from "../api";
import { AnswerPanel } from "../components/AnswerPanel";
import { AskBox } from "../components/AskBox";
import { EvidencePanel, type Cited } from "../components/EvidencePanel";
import { PaperMap } from "../components/PaperMap";
import { RouteMap } from "../components/RouteMap";
import { RunHeader, RunLinks } from "../components/RunHeader";
import { Skyline } from "../components/Skyline";
import { useLab, useRun } from "../lab";
import { explain, focusStation } from "../run";
import { useProbes } from "./Observatory";

const EXAMPLES = [
  { q: "How does LoRA reduce the number of trainable parameters when fine-tuning a large language model?", note: "A method question. Try requesting a change before you approve." },
  { q: "does RAG stop hallucinations", note: "Short and vague. In our evaluation it needed a second search, then failed verification." },
  { q: "How does ReAct interleave reasoning traces and actions, and why does that help?", note: "In our evaluation the AI had to correct its own draft." },
  { q: "tell me more", note: "Too vague to search. The run should pause and ask what you mean." },
  { q: "What is the weather in Cairo today?", note: "Outside the collection. It should be declined without a search." },
];

export function Studio({ id }: { id?: string }) {
  return id ? <RunStudio key={id} id={id} /> : <Ask />;
}

function Ask() {
  const { status, start, papers, space } = useLab();
  const [q, setQ] = useState("");
  return (
    <main className="ask-page deck">
      <div className="ask-main">
        <h1>What do you want to know?</h1>
        <p className="lead">Ask about large language models, RAG or agentic AI. Answers come only from the {papers.length || 162} indexed papers.</p>
        {SNAPSHOT ? <p className="lead">This website shows recorded runs. Open one from the list to explore it.</p> : <AskBox status={status} onStart={start} value={q} onValue={setQ} />}
        <ul className="examples" aria-label="Example questions">
          {EXAMPLES.map((e) => <li key={e.q}><button type="button" onClick={() => { setQ(e.q); document.getElementById("question")?.focus(); }}><span>{e.q}</span><small>{e.note}</small></button></li>)}
        </ul>
      </div>
      <div className="ask-side">{space ? <PaperMap space={space} papers={papers} onSelect={(p) => { location.hash = `#/evidence/${p}`; }} zoomable={false} /> : <Skyline papers={papers} />}</div>
    </main>
  );
}

function RunStudio({ id }: { id: string }) {
  const { papers, space, status, start } = useLab();
  const { view, events, lost, elapsed, decide } = useRun(id);
  const [cited, setCited] = useState<Cited | null>(null);
  const [next, setNext] = useState("");
  const lit = useMemo(() => new Map(view.passages.map((p) => [p.paper_id, p.rank])), [view.passages]);
  const probes = useProbes(view);
  if (!events.length) return <main className="deck nothing"><h1>{lost ? "This run was not found" : "Opening the run"}</h1>{lost && <a className="btn human" href="#/studio">Ask a question</a>}</main>;
  const detail = explain(view, focusStation(view));
  return (
    <main>
      <section className="deck run-deck" aria-label="Progress of this run">
        <RunHeader view={view} elapsed={elapsed}><RunLinks id={id} here="studio" /></RunHeader>
        <RouteMap view={view} selected={focusStation(view)} onSelect={() => { location.hash = `#/observatory/${id}`; }} />
        <p className="now" aria-live="polite"><b>{detail.title}.</b> {detail.why}</p>
      </section>
      {lost && view.status === "running" && <p className="alert" role="alert">The live connection dropped. Reconnecting.</p>}
      <div className="sheet-area">
        <AnswerPanel view={view} activeMarker={cited?.marker ?? null} onDecide={decide} onCite={(marker, sentence) => setCited({ marker, sentence, at: Date.now() })} />
        <section className="side" aria-label="Evidence">
          <header className="side-head"><h2>Evidence</h2>{view.passages.length > 0 && <span>{view.passages.length} passages from {lit.size} {lit.size === 1 ? "paper" : "papers"}</span>}</header>
          {space && view.outcome !== "direct" && <div className="mini-map"><PaperMap space={space} papers={papers} lit={lit} probes={probes} onSelect={(p) => { location.hash = `#/evidence/${p}`; }} zoomable={false} idleSpin={view.status === "running"} /></div>}
          {view.outcome === "direct" || view.outcome === "unclear" ? <p className="empty">This question did not need the paper collection.</p> : <EvidencePanel view={view} cited={cited} />}
        </section>
      </div>
      {!SNAPSHOT && <div className="ask-again"><AskBox compact status={status} onStart={start} value={next} onValue={setNext} /></div>}
    </main>
  );
}
