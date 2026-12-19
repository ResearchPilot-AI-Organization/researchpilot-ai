import { useEffect, useMemo, useState } from "react";
import { api, SNAPSHOT } from "../api";
import { MapKey, PaperMap, type Probe } from "../components/PaperMap";
import { Skyline } from "../components/Skyline";
import { useLab } from "../lab";
import type { Paper, PaperDetail, SearchResult } from "../types";

const DOMAINS = ["LLM", "RAG", "Agentic AI"];
const domainName = (d: string) => (d === "LLM" ? "LLMs" : d);

export function EvidenceExplorer({ paperId }: { paperId?: string }) {
  const { papers, space, status } = useLab();
  const [query, setQuery] = useState("");
  const [domain, setDomain] = useState("");
  const [result, setResult] = useState<SearchResult | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const open = (id: string) => { location.hash = `#/evidence/${id}`; };
  const paper = papers.find((p) => p.id === paperId);

  const search = async () => {
    if (query.trim().length < 2) return;
    setBusy(true); setError("");
    try { setResult(await api.search(query.trim(), domain)); if (paperId) location.hash = "#/evidence"; } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  const lit = useMemo(() => { const m = new Map<string, number>(); result?.passages.forEach((p) => { if (!m.has(p.paper_id)) m.set(p.paper_id, p.rank); }); return m; }, [result]);
  const probes = useMemo((): Probe[] => (result?.position ? [{ at: result.position, label: "Your search", kind: "question" }] : []), [result]);
  return (
    <main className="explorer">
      <section className="deck explorer-map">
        <header><h1>Evidence Explorer</h1>
          {!SNAPSHOT && <form className="search" onSubmit={(e) => { e.preventDefault(); void search(); }}>
            <label className="sr" htmlFor="evidence-search">Search passages by meaning</label>
            <input id="evidence-search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search 15,495 passages by meaning" />
            <select aria-label="Topic" value={domain} onChange={(e) => setDomain(e.target.value)}><option value="">All topics</option>{DOMAINS.map((d) => <option key={d} value={d}>{domainName(d)}</option>)}</select>
            <button className="btn human" disabled={busy || query.trim().length < 2 || !status || ["starting", "index"].includes(status.phase)}>{busy ? "Searching" : "Search"}</button>
          </form>}
          {error && <p className="form-error on-deck" role="alert">{error}</p>}
        </header>
        {space ? <PaperMap space={space} papers={papers} lit={lit} probes={probes} selected={paperId} onSelect={open} /> : <Skyline papers={papers} />}
        {space && <footer><MapKey /><p>Each dot is a paper, placed by the average of its passage embeddings. This 3D view keeps {Math.round(space.explained * 100)}% of the variation between papers, so treat distances as a guide. Drag to turn, scroll to zoom.</p></footer>}
      </section>
      <section className="explorer-side" aria-label={paper ? "Paper" : result ? "Search results" : "Paper library"}>
        {paper ? <PaperView key={paper.id} paper={paper} onBack={() => { location.hash = "#/evidence"; }} back={result ? "Back to results" : "All papers"} onOpen={open} />
          : result ? <Results result={result} onOpen={open} onClear={() => { setResult(null); setQuery(""); }} /> : <Library papers={papers} onOpen={open} />}
      </section>
    </main>
  );
}

function Results({ result: r, onOpen, onClear }: { result: SearchResult; onOpen: (id: string) => void; onClear: () => void }) {
  return (
    <>
      <header className="side-head"><h2>{r.passages.length} closest passages</h2><span>{r.ms.toFixed(0)} ms, no language model</span><button type="button" className="btn small" onClick={onClear}>Clear</button></header>
      <ol className="evidence">{r.passages.map((p) => (
        <li key={p.chunk_id}><span className="marker used">{p.rank}</span><div>
          <h3><button type="button" className="link" onClick={() => onOpen(p.paper_id)}>{p.title}</button></h3>
          <p className="meta"><span>p. {p.page_start}</span><span>Similarity {p.score?.toFixed(2)}</span><span>{domainName(p.domain ?? "")}</span></p>
          <p className="passage clip">{p.text.replace(/\s+/g, " ")}</p></div></li>))}</ol>
    </>
  );
}

function Library({ papers, onOpen }: { papers: Paper[]; onOpen: (id: string) => void }) {
  const [filter, setFilter] = useState("");
  const shown = papers.filter((p) => `${p.title} ${p.subtopic} ${p.domain} ${p.id}`.toLowerCase().includes(filter.toLowerCase()));
  const groups = new Map<string, Paper[]>();
  for (const p of shown) { const key = `${domainName(p.domain)}: ${p.subtopic}`; groups.set(key, [...(groups.get(key) ?? []), p]); }
  return (
    <>
      <header className="side-head"><h2>Paper library</h2><span>{shown.length} of {papers.length}</span></header>
      <div className="lib-filter"><label className="sr" htmlFor="lib">Filter by title or topic</label><input id="lib" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Filter by title or topic" /></div>
      {[...groups].sort(([a], [b]) => a.localeCompare(b)).map(([name, list]) => (
        <section key={name} className="lib-group"><h3>{name}<span>{list.length}</span></h3>
          <ul>{list.map((p) => <li key={p.id}><button type="button" onClick={() => onOpen(p.id)}>{p.title}<small>{p.month?.slice(0, 4)}</small></button></li>)}</ul></section>))}
      {!shown.length && <p className="empty">No paper matches “{filter}”. Try a broader word.</p>}
    </>
  );
}

function PaperView({ paper: p, onBack, back, onOpen }: { paper: Paper; onBack: () => void; back: string; onOpen: (id: string) => void }) {
  const { papers } = useLab();
  const [detail, setDetail] = useState<PaperDetail | null>(null);
  const [error, setError] = useState("");
  const [count, setCount] = useState(6);
  useEffect(() => { api.paper(p.id).then(setDetail).catch((e: Error) => setError(SNAPSHOT ? "Passages are available in the full app." : e.message)); }, [p.id]);
  return (
    <div className="paper">
      <button type="button" className="btn small" onClick={onBack}>{back}</button>
      <h2>{p.title}</h2>
      <p className="meta"><span>{domainName(p.domain)}</span><span>{p.subtopic}</span><span>{p.month?.slice(0, 4)}</span><a href={p.url} target="_blank" rel="noreferrer">arXiv {p.id}</a></p>
      {error && <p className="note">{error}</p>}
      {detail && <>
        <h3>Closest papers in the collection</h3>
        <ul className="related">{detail.related.map((r) => { const other = papers.find((x) => x.id === r.paper_id); return other && <li key={r.paper_id}><button type="button" onClick={() => onOpen(r.paper_id)}><span>{other.title}</span><b>{r.score.toFixed(2)}</b></button></li>; })}</ul>
        {detail.passages.length > 0 && <h3>Indexed passages <span>{detail.passages.length}</span></h3>}
        {SNAPSHOT && <p className="note">The indexed passages can be read in the full app.</p>}
        <ol className="passages">{detail.passages.slice(0, count).map((x) => <li key={x.chunk_id}><small>p. {x.page}</small><p className="passage">{x.text.replace(/\s+/g, " ")}</p></li>)}</ol>
        {count < detail.passages.length && <button type="button" className="btn small" onClick={() => setCount(count + 12)}>Show more passages</button>}
      </>}
    </div>
  );
}
