import { Fragment, useEffect, useState } from "react";
import { ROUTES, type View } from "../run";
import { addedWords, parseCitations } from "../text";

type Decide = (body: { action?: string; feedback?: string; reply?: string }) => Promise<void>;

interface Banner { tone: "work" | "human" | "good" | "stop"; title: string; note: string }

function banner(v: View): Banner {
  if (v.status === "interrupted") return { tone: "stop", title: "Not finished", note: "The app was closed while this run was open" };
  if (v.status === "error") return { tone: "stop", title: "The run failed", note: "Nothing was released" };
  if (v.pause === "clarification") return { tone: "human", title: "One detail is needed", note: "The run is paused until you reply" };
  if (v.pause === "review") return { tone: "human", title: "Draft, waiting for your review", note: "Passed AI verification. Not final." };
  switch (v.outcome) {
    case "approved": return { tone: "good", title: "Final answer", note: "AI verified and approved by you" };
    case "rejected": return { tone: "stop", title: "Rejected", note: "No final answer was released" };
    case "withheld": return { tone: "stop", title: "Answer withheld", note: "It could not be verified" };
    case "no_evidence": return { tone: "stop", title: "Not enough evidence", note: "The model was not asked to guess" };
    case "answered": return { tone: "stop", title: "Unverified answer", note: "This mode has no verification or review" };
    case "unclear": return { tone: "stop", title: "Question unclear", note: "Nothing was searched" };
    case "direct": return { tone: "good", title: ROUTES[v.route ?? ""] ?? "Direct reply", note: "No paper search was needed" };
  }
  if (v.stations.change.state === "active" || (v.counts.human > 0 && v.versions.at(-1)?.verdict === "unchecked")) return { tone: "work", title: "Applying your changes", note: "The result is verified before it returns to you" };
  if (v.current === "revise") return { tone: "work", title: "Correcting the draft", note: "The verifier found problems" };
  if (v.versions.length) return { tone: "work", title: "Unverified draft", note: "Being checked against the evidence" };
  if (v.current === "write") return { tone: "work", title: "Writing a draft", note: "Using only the selected passages" };
  if (v.current === "route" || !v.steps.length) return { tone: "work", title: "Reading the question", note: "Choosing a path" };
  if (v.counts.retries) return { tone: "work", title: "Searching again", note: "The first results were too weak" };
  return { tone: "work", title: "Finding evidence", note: "No draft yet" };
}

export function AnswerPanel({ view: v, onCite, onDecide, activeMarker }: {
  view: View; onCite: (marker: number, sentence: string) => void; onDecide: Decide; activeMarker: number | null;
}) {
  const b = banner(v);
  const versions = v.versions.filter((x) => x.text !== null);
  const [pick, setPick] = useState<number | null>(null);
  useEffect(() => setPick(null), [versions.length]);
  const index = pick ?? versions.length - 1;
  const shown = versions[index];
  const hidden = v.outcome === "rejected" || v.outcome === "withheld";
  const valid = new Set(v.answer?.evidence.map((e) => e.marker) ?? v.passages.map((p) => p.rank));
  return (
    <article className={`answer ${b.tone}`} aria-label="Answer">
      <header><h2>{b.title}</h2><span>{b.note}</span>{v.outcome === "approved" && <CopyButton view={v} />}</header>
      {versions.length > 1 && (
        <div className="versions" role="group" aria-label="Versions of this draft">
          {versions.map((x, i) => (
            <button key={i} type="button" aria-pressed={i === index} className={x.by} onClick={() => setPick(i)}>
              {x.label}<small>{x.verdict === "passed" ? "Passed" : x.verdict === "failed" ? "Failed check" : "Checking"}</small>
            </button>
          ))}
        </div>
      )}
      <div className="answer-body">
        {v.status === "error" && <p className="plain">{v.error}. Check the terminal for details, then ask the question again.</p>}
        {v.outcome === "direct" && <Prose text={v.directAnswer} valid={valid} active={null} onCite={onCite} />}
        {v.status === "interrupted" && <p className="plain">A paused run can only continue while the app stays open. Ask the question again to review a new draft.</p>}
        {v.outcome === "no_evidence" && <p className="plain">The closest passages scored below the cut-off after {v.attempts.length} {v.attempts.length === 1 ? "search" : "searches"}. Try naming a method, a paper or a more specific question.</p>}
        {v.outcome === "rejected" && <p className="plain">You rejected this draft{v.decisions.at(-1)?.feedback ? `: “${v.decisions.at(-1)!.feedback}”` : "."} The versions below are kept for the record only.</p>}
        {v.outcome === "withheld" && <p className="plain">{v.withheldReason ? `The last check reported: ${v.withheldReason} ` : ""}The versions below failed and should not be used as an answer.</p>}
        {shown && v.outcome !== "no_evidence" && v.outcome !== "direct" && (
          <div className={hidden ? "prose-wrap unusable" : "prose-wrap"}>
            {v.answer?.insufficient_evidence && index === versions.length - 1 && <p className="limited">The model reports that the passages do not fully answer the question.</p>}
            <Prose text={shown.text!} valid={valid} active={activeMarker} onCite={onCite} />
            {shown.verdict === "failed" && shown.feedback.length > 0 && <div className="feedback"><b>What the check found</b><ul>{shown.feedback.map((f, i) => <li key={i}>{f}</li>)}</ul></div>}
          </div>
        )}
        {!shown && v.status === "running" && <QueryTrail view={v} />}
      </div>
      {v.pause === "review" && <Review key={v.counts.human} view={v} onDecide={onDecide} />}
      {v.pause === "clarification" && <Clarify question={v.clarification} onDecide={onDecide} />}
    </article>
  );
}

export function Prose({ text, valid, active, onCite }: { text: string; valid: Set<number>; active: number | null; onCite: (m: number, s: string) => void }) {
  return (
    <div className="prose">
      {text.split(/\n{2,}/).map((p, i) => (
        <p key={i}>{parseCitations(p).map((part, j) => "text" in part ? <Fragment key={j}>{part.text}</Fragment>
          : part.markers.map((m) => valid.has(m)
            ? <button key={`${j}-${m}`} type="button" className={m === active ? "cite on" : "cite"} aria-label={`Show source ${m}`} onClick={() => onCite(m, part.sentence)}>{m}</button>
            : <span key={`${j}-${m}`} className="cite bad" title="No such passage">{m}</span>))}</p>
      ))}
    </div>
  );
}

function QueryTrail({ view: v }: { view: View }) {
  const latest = v.attempts.at(-1);
  return (
    <div className="trail">
      <div><small>You asked</small><p>{v.question}</p></div>
      {v.query && <div><small>Rewritten for search</small><p>{addedWords(v.question, v.query).map((w, i) => <Fragment key={i}>{w.added ? <mark>{w.text}</mark> : w.text} </Fragment>)}</p></div>}
      {latest?.grade && <div><small>Best match so far</small><p>{latest.score?.toFixed(2)} similarity</p></div>}
    </div>
  );
}

function useSend(onDecide: Decide) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const send = async (body: Parameters<Decide>[0]) => {
    setBusy(true); setError("");
    try { await onDecide(body); } catch (e) { setError((e as Error).message); setBusy(false); }
  };
  return { busy, error, send };
}

export function Review({ view: v, onDecide }: { view: View; onDecide: Decide }) {
  const [feedback, setFeedback] = useState("");
  const { busy, error, send } = useSend(onDecide);
  const left = v.limits!.human_revisions - v.counts.human;
  return (
    <form className="review" onSubmit={(e) => e.preventDefault()}>
      <label htmlFor="feedback">{left > 0 ? "Approve it, or say what should change" : "Both change requests are used. Approve or reject."}</label>
      <textarea id="feedback" rows={2} maxLength={2000} value={feedback} onChange={(e) => setFeedback(e.target.value)}
        placeholder={left > 0 ? "For example: explain the mechanism in more detail" : "Optional reason"} />
      <div className="review-row">
        <button type="button" className="btn dark" disabled={busy} onClick={() => send({ action: "approve", feedback })}>Approve answer</button>
        <button type="button" className="btn outline" disabled={busy || !feedback.trim() || left <= 0} onClick={() => send({ action: "request_changes", feedback })}>Request changes</button>
        <button type="button" className="btn text" disabled={busy} onClick={() => send({ action: "reject", feedback })}>Reject</button>
        <span>{left} change {left === 1 ? "request" : "requests"} left</span>
      </div>
      {error && <p className="form-error" role="alert">{error}</p>}
    </form>
  );
}

function Clarify({ question, onDecide }: { question: string; onDecide: Decide }) {
  const [reply, setReply] = useState("");
  const { busy, error, send } = useSend(onDecide);
  return (
    <form className="review" onSubmit={(e) => { e.preventDefault(); void send({ reply }); }}>
      <label htmlFor="reply">{question || "What exactly do you want to know?"}</label>
      <textarea id="reply" rows={2} value={reply} onChange={(e) => setReply(e.target.value)} />
      <div className="review-row"><button className="btn dark" disabled={busy || !reply.trim()}>Send and continue</button></div>
      {error && <p className="form-error" role="alert">{error}</p>}
    </form>
  );
}

export function CopyButton({ view }: { view: View }) {
  const [label, setLabel] = useState("Copy with references");
  const copy = async () => {
    const a = view.answer!;
    try { await navigator.clipboard.writeText(`${a.answer}\n\n${a.citations.map((c) => c.reference).join("\n")}`); setLabel("Copied"); }
    catch { setLabel("Could not copy"); }
    setTimeout(() => setLabel("Copy with references"), 1800);
  };
  return <button type="button" className="copy" onClick={copy}>{label}</button>;
}
