import { useEffect, useRef, useState } from "react";
import type { View } from "../run";
import { closestSentence } from "../text";
import type { Evidence } from "../types";
export interface Cited { marker: number; sentence: string; at: number }

export function EvidencePanel({ view, cited }: { view: View; cited: Cited | null }) {
  const evidence = view.answer?.evidence ?? [];
  const used = new Set(view.answer?.citations.map((c) => c.marker));
  const [open, setOpen] = useState<Set<number>>(new Set());
  const [compare, setCompare] = useState<number[]>([]);
  const list = useRef<HTMLOListElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    if (!cited) return;
    setOpen((o) => new Set(o).add(cited.marker));
    const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    requestAnimationFrame(() => list.current?.querySelector(`[data-marker="${cited.marker}"]`)?.scrollIntoView({ block: "nearest", behavior: smooth ? "smooth" : "auto" }));
  }, [cited]);

  if (!evidence.length) {
    if (!view.passages.length) return <p className="empty">Passages appear here as soon as the first search finishes.</p>;
    return (
      <ol className="evidence">
        {view.passages.map((p) => (
          <li key={p.chunk_id}><span className="marker">{p.rank}</span><div><h3>{p.title}</h3><p className="meta"><span>p. {p.page_start}</span><span>Similarity {p.score?.toFixed(2)}</span></p></div></li>
        ))}
      </ol>
    );
  }
  const toggle = (m: number) => setOpen((o) => { const n = new Set(o); if (!n.delete(m)) n.add(m); return n; });
  const pair = compare.map((m) => evidence.find((e) => e.marker === m)!).filter(Boolean);
  return (
    <>
      <div className="compare-bar">
        <span>{compare.length === 2 ? "Two passages selected" : "Select two passages to compare"}</span>
        <button type="button" className="btn small" disabled={compare.length !== 2} onClick={() => dialog.current?.showModal()}>Compare</button>
      </div>
      <ol className="evidence" ref={list}>
        {evidence.map((e) => {
          const active = cited?.marker === e.marker;
          const expanded = open.has(e.marker);
          return (
            <li key={e.chunk_id} data-marker={e.marker} className={active ? "active" : ""}>
              <span className={used.has(e.marker) ? "marker used" : "marker"}>{e.marker}</span>
              <div>
                <h3>{e.title}</h3>
                <Meta e={e} used={used.has(e.marker)} />
                <p className={expanded ? "passage" : "passage short"}>
                  {active ? closestSentence(e.text, cited.sentence).map((x, i) => x.match ? <mark key={i}>{x.text} </mark> : <span key={i}>{x.text} </span>) : e.text.replace(/\s+/g, " ")}
                </p>
                {active && <p className="hint">Highlighted: the sentence with the closest wording to the cited claim</p>}
                <div className="evidence-actions">
                  <button type="button" onClick={() => toggle(e.marker)} aria-expanded={expanded}>{expanded ? "Show less" : "Read passage"}</button>
                  <label><input type="checkbox" checked={compare.includes(e.marker)}
                    onChange={() => setCompare((c) => c.includes(e.marker) ? c.filter((m) => m !== e.marker) : [...c.slice(-1), e.marker])} />Compare</label>
                </div>
              </div>
            </li>
          );
        })}
      </ol>
      <dialog ref={dialog} className="compare" aria-label="Compare passages" onClick={(ev) => { if (ev.target === dialog.current) dialog.current?.close(); }}>
        <div className="compare-inner">
          <header><h2>Compare passages</h2><button type="button" className="btn small" onClick={() => dialog.current?.close()}>Close</button></header>
          <div className="compare-cols">{pair.map((e) => <section key={e.marker}><h3>{e.marker}. {e.title}</h3><Meta e={e} used={used.has(e.marker)} /><p className="passage">{e.text.replace(/\s+/g, " ")}</p></section>)}</div>
        </div>
      </dialog>
    </>
  );
}

function Meta({ e, used }: { e: Evidence; used: boolean }) {
  return (
    <p className="meta">
      {e.pages && <span>{e.pages}</span>}
      {e.score !== null && <span>Similarity {e.score.toFixed(2)}</span>}
      <span>{used ? "Cited" : "Not cited"}</span>
      {e.source_url && /^https?:/.test(e.source_url) && <a href={e.source_url} target="_blank" rel="noreferrer">Open paper</a>}
    </p>
  );
}
