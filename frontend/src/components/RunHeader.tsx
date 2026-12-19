import type { View } from "../run";

/** Question, processing time and the three bounded loops. */
export function RunHeader({ view: v, elapsed, children }: { view: View; elapsed: number; children?: React.ReactNode }) {
  const L = v.limits!;
  return (
    <div className="run-head">
      <div><h1>{v.question}</h1>{v.firstAsked && <p className="first-asked">You first asked “{v.firstAsked}”</p>}{children}</div>
      <dl className="counters">
        {v.modelUsed && <div><dt>Model</dt><dd>{v.modelUsed}</dd></div>}
        <div><dt>Processing time</dt><dd>{(elapsed / 1000).toFixed(1)} s</dd></div>
        <Counter name="Search retries" used={v.counts.retries} max={L.search_retries} />
        <Counter name="AI revisions" used={v.counts.ai} max={L.ai_revisions} />
        <Counter name="Your changes" used={v.counts.human} max={L.human_revisions} human />
      </dl>
    </div>
  );
}
function Counter({ name, used, max, human }: { name: string; used: number; max: number; human?: boolean }) {
  return (
    <div className={human ? "human" : ""}><dt>{name}</dt>
      <dd><span className="pips" aria-hidden="true">{Array.from({ length: max }, (_, i) => <i key={i} className={i < used ? "on" : ""} />)}</span>{used} of {max}</dd></div>
  );
}

/** Links between the workspaces of one run. */
export function RunLinks({ id, here }: { id: string; here: string }) {
  return (
    <nav className="run-links" aria-label="This run in other workspaces">
      {[["studio", "Answer"], ["observatory", "Workflow"], ["verification", "Verification"], ["review", "Review"]].map(([page, name]) => (
        <a key={page} href={`#/${page}/${id}`} aria-current={page === here ? "page" : undefined}>{name}</a>
      ))}
    </nav>
  );
}

export function NoRun({ title, text }: { title: string; text: string }) {
  return <main className="nothing deck"><h1>{title}</h1><p className="lead">{text}</p><a className="btn human" href="#/studio">Ask a question</a></main>;
}
