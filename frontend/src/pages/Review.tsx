import { AnswerPanel } from "../components/AnswerPanel";
import { NoRun, RunHeader, RunLinks } from "../components/RunHeader";
import { useLab, useRun } from "../lab";
import { runLabel } from "../run";
import { tone } from "../components/Shell";

export function ReviewPage({ id }: { id?: string }) {
  const { runs } = useLab();
  const queue = runs.filter((r) => r.status === "paused");
  const decided = runs.filter((r) => r.status === "done" && (r.outcome === "approved" || r.outcome === "rejected"));
  const run = id ?? queue[0]?.id ?? decided[0]?.id;
  if (!run) return <NoRun title="Nothing needs your review" text="Verified drafts pause here until you approve them, reject them or ask for changes." />;
  return (
    <main className="review-page">
      <section className="queue" aria-label="Review queue">
        <h1>Human Review</h1>
        <Group title="Waiting for you" items={queue} current={run} empty="Nothing is waiting." />
        <Group title="Decided" items={decided} current={run} empty="No decisions yet." />
      </section>
      <Run key={run} id={run} />
    </main>
  );
}

function Group({ title, items, current, empty }: { title: string; items: ReturnType<typeof useLab>["runs"]; current: string; empty: string }) {
  return (
    <div><h2>{title} <span>{items.length}</span></h2>
      {items.length ? <ul>{items.map((r) => <li key={r.id}><a href={`#/review/${r.id}`} aria-current={r.id === current ? "true" : undefined}><i className={tone(r.status, r.outcome)} aria-hidden="true" /><span>{r.question}<small>{runLabel(r)}</small></span></a></li>)}</ul> : <p>{empty}</p>}
    </div>
  );
}

const ACTION: Record<string, string> = { approve: "You approved the answer", reject: "You rejected the draft", request_changes: "You requested changes", clarify: "You clarified the question" };

function Run({ id }: { id: string }) {
  const { view: v, events, elapsed, decide, lost } = useRun(id);
  if (!events.length) return <div className="nothing">{lost ? "This run was not found" : "Opening the run"}</div>;
  return (
    <div className="review-main">
      <section className="deck run-deck verify-deck"><RunHeader view={v} elapsed={elapsed}><RunLinks id={id} here="review" /></RunHeader></section>
      <div className="review-cols">
        <AnswerPanel view={v} activeMarker={null} onDecide={decide} onCite={() => { location.hash = `#/studio/${id}`; }} />
        <section className="card">
          <h2>Your decisions on this run</h2>
          <ol className="decisions">
            {v.decisions.filter((d) => d.action === "clarify").map((d, i) => <li key={`c${i}`} className="person"><b>{ACTION.clarify}</b><span>“{d.feedback}”</span></li>)}
            {v.checks.length > 0 && <li className="machine"><b>{v.checks.some((c) => c.passed) ? "Draft passed AI verification" : "Draft failed AI verification"}</b><span>{v.checks.length} {v.checks.length === 1 ? "check" : "checks"}, {v.counts.ai} AI {v.counts.ai === 1 ? "revision" : "revisions"}</span></li>}
            {v.decisions.filter((d) => d.action !== "clarify").map((d, i, all) => <li key={i} className="person"><b>{ACTION[d.action]}</b>{d.feedback && <span>“{d.feedback}”</span>}{d.action === "request_changes" && <span>{v.status === "running" && i === all.length - 1 ? "Being revised and verified now" : v.outcome === "withheld" && i === all.length - 1 ? "The changed draft failed verification, so it was withheld" : "The draft was revised and verified again"}</span>}</li>)}
            {v.pause && <li className="person now-step"><b>Waiting for your decision</b><span>LangGraph saved the run at this point</span></li>}
          </ol>
        </section>
      </div>
    </div>
  );
}
