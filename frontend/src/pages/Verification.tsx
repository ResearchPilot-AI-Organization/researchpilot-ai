import { useMemo, useState } from "react";
import { NoRun, RunHeader, RunLinks } from "../components/RunHeader";
import { useLab, useRun } from "../lab";
import type { Version, View } from "../run";
import { closestSentence, parseCitations, wordDiff } from "../text";

export function VerificationPage({ id }: { id?: string }) {
  const { runs } = useLab();
  const run = id ?? runs.find((r) => r.pipeline === "verified" && r.outcome !== "direct" && r.outcome !== "no_evidence")?.id;
  if (!run) return <NoRun title="Nothing has been verified yet" text="Ask a research question. Each check and correction appears here." />;
  return <Run key={run} id={run} />;
}

function Run({ id }: { id: string }) {
  const { view: v, events, lost, elapsed } = useRun(id);
  const versions = v.versions.filter((x) => x.text !== null);
  const [pick, setPick] = useState<number | null>(null);
  if (!events.length) return <main className="deck nothing"><h1>{lost ? "This run was not found" : "Opening the run"}</h1></main>;
  const at = Math.min(pick ?? versions.length - 1, versions.length - 1);
  const failed = v.checks.filter((c) => !c.passed).length;
  return (
    <main>
      <section className="deck run-deck verify-deck">
        <RunHeader view={v} elapsed={elapsed}><RunLinks id={id} here="verification" /></RunHeader>
        {v.checks.length > 0 && <p className="verdict">{v.checks.at(-1)!.passed
          ? failed ? `The checker rejected ${failed} ${failed === 1 ? "version" : "versions"}, then accepted the corrected one.` : "The checker accepted every version it saw."
          : v.status === "running" ? "The latest check found problems." : `The checker rejected ${failed === 1 ? "the only version" : `all of the last ${failed} versions`}. Nothing was released.`}</p>}
        {versions.length > 0 && <ol className="timeline">{versions.map((x, i) => (
          <li key={i}><button type="button" aria-pressed={i === at} className={`${x.verdict} ${x.by}`} onClick={() => setPick(i)}><b>{x.label}</b><span>{x.verdict === "passed" ? "Passed" : x.verdict === "failed" ? "Rejected" : "Not checked"}</span></button></li>))}</ol>}
      </section>
      {!versions.length ? <p className="empty wide-empty">{v.status === "running" ? "The first draft is not ready yet." : "This run has no draft to verify."}</p> : (
        <div className="verify-grid">
          <Compare now={versions[at]} before={versions[at - 1]} />
          <Checks version={versions[at]} view={v} />
          <Claims version={versions[at]} view={v} />
        </div>
      )}
    </main>
  );
}

function Compare({ now, before }: { now: Version; before?: Version }) {
  const diff = useMemo(() => (before ? wordDiff(before.text!, now.text!) : null), [before, now]);
  return (
    <section className="card wide">
      <h2>{before ? `From “${before.label}” to “${now.label}”` : now.label}</h2>
      {diff ? (
        <div className="diff">
          <div><h3>{before!.label}</h3><p className="prose">{diff.filter((d) => d.kind !== "added").map((d, i) => d.kind === "removed" ? <del key={i}>{d.text}</del> : <span key={i}>{d.text}</span>)}</p></div>
          <div><h3>{now.label}</h3><p className="prose">{diff.filter((d) => d.kind !== "removed").map((d, i) => d.kind === "added" ? <ins key={i}>{d.text}</ins> : <span key={i}>{d.text}</span>)}</p></div>
        </div>
      ) : <><p className="note">This is the first version, so there is nothing to compare it with.</p><p className="prose single">{now.text}</p></>}
    </section>
  );
}

function Checks({ version: x, view: v }: { version: Version; view: View }) {
  const valid = new Set(v.answer?.evidence.map((e) => e.marker) ?? v.passages.map((p) => p.rank));
  const markers = x.text!.split("\n").flatMap((p) => parseCitations(p).flatMap((c) => ("markers" in c ? c.markers : [])));
  const bad = [...new Set(markers.filter((m) => !valid.has(m)))];
  const rulesOk = markers.length > 0 && !bad.length;
  return (
    <section className="card">
      <h2>What the checker looked at</h2>
      <ol className="checks">
        <li className={markers.length ? "pass" : "fail"}><b>Has citations</b><span>{markers.length ? `${markers.length} citation ${markers.length === 1 ? "marker" : "markers"}` : "None found"}</span></li>
        <li className={bad.length ? "fail" : "pass"}><b>Citations exist</b><span>{bad.length ? `No such passage: ${bad.join(", ")}` : "Every marker points to a retrieved passage"}</span></li>
        <li className={!rulesOk ? "skip" : x.verdict === "passed" ? "pass" : x.verdict === "failed" ? "fail" : "skip"}><b>Qwen rereads it against the evidence</b><span>{!rulesOk ? "Skipped, because a rule failed first" : x.verdict === "passed" ? "Accepted" : x.verdict === "failed" ? "Rejected" : "Not checked"}</span></li>
      </ol>
      {x.feedback.length > 0 && <div className="feedback"><b>Feedback sent back to the model</b><ul>{x.feedback.map((f, i) => <li key={i}>{f}</li>)}</ul></div>}
    </section>
  );
}

function Claims({ version: x, view: v }: { version: Version; view: View }) {
  const evidence = v.answer?.evidence ?? [];
  const claims = x.text!.split(/\n+/).flatMap((p) => p.split(/(?<=[.!?](?:\s*\[[^\]]*\])*)\s+(?=[A-Z“"(])/)).filter((t) => t.trim()).map((text) => {
    const parts = parseCitations(text);
    return { text: parts.map((c) => ("text" in c ? c.text : "")).join("").replace(/\s+([.,])/g, "$1").trim(), markers: [...new Set(parts.flatMap((c) => ("markers" in c ? c.markers : [])))] };
  });
  const cited = claims.filter((c) => c.markers.length).length;
  return (
    <section className="card">
      <h2>{cited} of {claims.length} sentences carry a citation</h2>
      <p className="note">Under each sentence is the cited passage text with the closest wording. This is a reading aid, not proof that the claim is supported.</p>
      <ol className="claims">{claims.map((c, i) => (
        <li key={i} className={c.markers.length ? "" : "bare"}><p>{c.text}</p>
          {c.markers.map((m) => { const e = evidence.find((y) => y.marker === m); const near = e && closestSentence(e.text, c.text).find((s) => s.match); return <p key={m} className="near"><span className="marker used">{m}</span><span>{!e ? "No such passage" : near ? near.text : `${e.title}: no similar wording found`}</span></p>; })}
          {!c.markers.length && <p className="near"><span>No citation</span></p>}
        </li>))}</ol>
    </section>
  );
}
