import { useEffect, useMemo, useRef, useState } from "react";
import { PaperMap, type Probe } from "../components/PaperMap";
import { RouteMap } from "../components/RouteMap";
import { NoRun, RunHeader, RunLinks } from "../components/RunHeader";
import { useLab, useRun } from "../lab";
import { buildView, explain, focusStation, NODE_INFO, seconds, type Span, type StationId, type View } from "../run";

/** Where each search query landed on the paper map. */
export function useProbes(view: View): Probe[] {
  return useMemo(() => view.attempts.filter((a) => a.position).map((a, i): Probe => ({ at: a.position!, label: i ? "Rewritten query" : "Your question", kind: i ? "rewrite" : "question" })), [view.attempts]);
}

/** Steps through a run's recorded events. `at` is how many events are shown. */
export function useReplay(total: number, live: boolean) {
  const [at, setAt] = useState<number | null>(null);          // null: follow the newest event
  const [playing, setPlaying] = useState(false);
  const shown = at ?? total;
  useEffect(() => {
    if (!playing) return;
    if (shown >= total) { setPlaying(false); setAt(null); return; }
    const t = setTimeout(() => setAt(shown + 1), 420);
    return () => clearTimeout(t);
  }, [playing, shown, total]);
  return {
    shown, playing, following: at === null, live,
    play: () => { if (shown >= total) setAt(1); setPlaying(true); }, pause: () => setPlaying(false),
    go: (n: number) => { setPlaying(false); setAt(n >= total ? null : Math.max(1, n)); },
  };
}

export function ReplayBar({ replay: r, total, time }: { replay: ReturnType<typeof useReplay>; total: number; time: number }) {
  return (
    <div className="replay">
      <button type="button" className="btn small" onClick={r.playing ? r.pause : r.play}>{r.playing ? "Pause" : "Replay run"}</button>
      <button type="button" className="step" aria-label="Previous event" disabled={r.shown <= 1} onClick={() => r.go(r.shown - 1)}>‹</button>
      <input type="range" min={1} max={total} value={r.shown} onChange={(e) => r.go(+e.target.value)} aria-label="Position in the recorded run" />
      <button type="button" className="step" aria-label="Next event" disabled={r.shown >= total} onClick={() => r.go(r.shown + 1)}>›</button>
      <span>{r.following && r.live ? "Live" : `Event ${r.shown} of ${total}, ${seconds(time)}`}</span>
    </div>
  );
}

export function Observatory({ id }: { id?: string }) {
  const { runs } = useLab();
  const run = id ?? runs[0]?.id;
  if (!run) return <NoRun title="No workflow to watch yet" text="Ask a question, and every step the agents take appears here." />;
  return <Run key={run} id={run} />;
}

function Run({ id }: { id: string }) {
  const { papers, space } = useLab();
  const { events, view: full, lost, elapsed } = useRun(id);
  const replay = useReplay(events.length, full.status === "running");
  const view = useMemo(() => (replay.following ? full : buildView(events.slice(0, replay.shown))), [events, full, replay.following, replay.shown]);
  const [picked, setPicked] = useState<StationId | null>(null);
  const [span, setSpan] = useState<number | null>(null);
  const lit = useMemo(() => new Map(view.passages.map((p) => [p.paper_id, p.rank])), [view.passages]);
  const probes = useProbes(view);
  useEffect(() => setPicked(null), [replay.shown]);
  if (!events.length) return <main className="deck nothing"><h1>{lost ? "This run was not found" : "Opening the run"}</h1></main>;
  const station = picked ?? focusStation(view);
  const detail = explain(view, station);
  const active = view.spans.find((s) => s.seq === span) ?? view.spans.findLast((s) => !picked || s.station === picked) ?? view.spans.at(-1);
  return (
    <main className="deck lab">
      <RunHeader view={full} elapsed={replay.following ? elapsed : view.elapsed}><RunLinks id={id} here="observatory" /></RunHeader>
      <RouteMap view={view} selected={station} onSelect={(s) => { setPicked(s); setSpan(null); }} />
      <ReplayBar replay={replay} total={events.length} time={view.elapsed} />
      <div className="lab-grid">
        <section className="panel" aria-live="polite">
          <h2>{detail.title}</h2><p>{detail.why}</p>
          <dl className="facts">{detail.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
          <h3>Decisions so far</h3>
          <ol className="log">{view.steps.filter((s) => ["route", "grade", "verify", "review"].includes(s.station) && s.detail).map((s, i) => (
            <li key={i}><button type="button" onClick={() => { setPicked(s.station); setSpan(null); }}><b>{s.title}</b><span>{s.detail}</span></button></li>))}</ol>
        </section>
        <section className="panel map-panel">
          <h2>{!view.attempts.length ? (view.outcome ? "No search was needed" : "The paper collection") : view.attempts.length > 1 ? "The rewrite moved the search" : "Where the search landed"}</h2>
          {space ? <PaperMap space={space} papers={papers} lit={lit} probes={probes} onSelect={(p) => { location.hash = `#/evidence/${p}`; }} idleSpin={false} /> : <p>The paper map is not available yet.</p>}
        </section>
      </div>
      <section className="panel trace">
        <div className="trace-head"><h2>Execution trace</h2><p>Every node LangGraph reported, with its measured time. Time spent waiting for you is not counted.</p></div>
        <div className="trace-body">
          <Waterfall spans={view.spans} total={Math.max(view.elapsed, 1)} selected={active?.seq} onSelect={(s) => { setSpan(s.seq); setPicked(s.station); }} />
          {active && <SpanDetail span={active} />}
        </div>
      </section>
    </main>
  );
}

function Waterfall({ spans, total, selected, onSelect }: { spans: Span[]; total: number; selected?: number; onSelect: (s: Span) => void }) {
  const list = useRef<HTMLOListElement>(null);
  return (
    <div className="waterfall">
      <div className="w-scale" aria-hidden="true"><span>0 s</span><span>{seconds(total / 2)}</span><span>{seconds(total)}</span></div>
      <ol ref={list}>
        {spans.map((s) => {
          const ms = s.running ? total - s.start : s.ms;
          return (
            <li key={s.seq}><button type="button" aria-pressed={s.seq === selected} onClick={() => onSelect(s)}>
              <span className={s.parent ? "w-name inner" : "w-name"}>{s.node}</span>
              <span className="w-bar"><i className={`${s.node === "human_review" || s.node === "clarify" ? "human" : s.model ? "model" : ""}${s.running ? " running" : ""}`} style={{ left: `${Math.min(99.4, (s.start / total) * 100)}%`, width: `${Math.max(0.6, (ms / total) * 100)}%` }} /></span>
              <span className="w-ms">{s.running ? "Running" : seconds(s.ms)}</span>
            </button></li>
          );
        })}
      </ol>
      <p className="map-key"><span className="key"><i style={{ background: "#fff" }} />Called Qwen</span><span className="key"><i style={{ background: "var(--rail)" }} />Code only</span><span className="key"><i style={{ background: "var(--human)" }} />Person</span></p>
    </div>
  );
}

function SpanDetail({ span }: { span: Span }) {
  return (
    <div className="span-detail">
      <h3>{span.node}</h3><p>{NODE_INFO[span.node] ?? ""}{span.parent && `. Runs inside ${span.parent}.`}</p>
      <h4>Recorded output</h4>
      <pre tabIndex={0}>{span.running ? "Still running" : JSON.stringify(span.data, null, 2)}</pre>
    </div>
  );
}
