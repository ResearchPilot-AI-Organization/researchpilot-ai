import { useEffect, useState } from "react";
import { api } from "../api";
import { useLab } from "../lab";
import type { Evaluation, EvalQuestion, Metrics, Pipeline } from "../types";

const NAMES = ["Traditional RAG", "Agentic RAG", "Verified agentic RAG"];
const KEYS: Pipeline[] = ["traditional", "agentic", "verified"];
const QUALITY: [string, string][] = [["faithfulness", "Faithfulness"], ["citation_correctness", "Citation correctness"], ["completeness", "Completeness"], ["relevance", "Relevance"]];
type SetName = "standard" | "hard";

export function EvaluationPage() {
  const [data, setData] = useState<Evaluation | null>(null);
  const [error, setError] = useState("");
  const [set, setSet] = useState<SetName>("standard");
  useEffect(() => { api.evaluation().then(setData).catch((e: Error) => setError(e.message)); }, []);
  if (error) return <p className="alert" role="alert">{error}</p>;
  if (!data) return <main className="deck eval-head"><h1>Evaluation</h1></main>;
  const m = data.sets[set];
  if (!m.citation_coverage) return <main className="deck eval-head"><h1>Evaluation</h1><p className="lead">No results were found in docs/rag_pipeline_evaluation.md.</p></main>;
  const n = m.questions[0];
  const [, before, after] = m.latency_s;
  return (
    <main>
      <section className="deck eval-head">
        <div>
          <h1>Verification gets every answer cited, but takes longer</h1>
          <p className="lead">On {n} {set === "standard" ? "standard" : "harder"} questions, citation coverage went from {m.citation_coverage[1].toFixed(1)}% to {m.citation_coverage[2].toFixed(1)}%. The average answer took {(after - before).toFixed(1)} seconds longer.</p>
        </div>
        <div className="switch" role="group" aria-label="Question set">
          <button type="button" aria-pressed={set === "standard"} onClick={() => setSet("standard")}>Standard, {data.sets.standard.questions?.[0]} questions</button>
          <button type="button" aria-pressed={set === "hard"} onClick={() => setSet("hard")}>Harder, {data.sets.hard.questions?.[0]} questions</button>
        </div>
      </section>
      <div className="eval">
        <Bars title="Answers with a valid citation" note="Share of answered questions. Higher is better." values={m.citation_coverage} max={100} format={(x) => `${x.toFixed(1)}%`} />
        <Bars title="Average time per answer" note="Measured on a MacBook Air M5. Lower is better." values={m.latency_s} max={16} format={(x) => `${x.toFixed(1)} s`} />
        <section className="card wide">
          <h2>Quality did not improve on every measure</h2>
          <p className="note">Scores from 0 to 2, judged by Qwen2.5-3B, the same model that wrote the answers. This is automated assessment, not human expert review.</p>
          <QualityTable m={m} />
        </section>
        {data.sets.external.faithfulness && (
          <section className="card wide">
            <h2>A second model as judge, on three questions</h2>
            <p className="note">ChatGPT scored three questions chosen for diagnosis. They do not represent the full set, and this is also not human review.</p>
            <QualityTable m={data.sets.external} />
          </section>
        )}
        <Questions set={set} run={data.runs[set]} />
        <section className="card wide">
          <h2>Base and fine-tuned model</h2>
          {data.peft ? (
            <div className="scroll"><table><thead><tr><th scope="col">Measure</th><th scope="col">Base Qwen</th><th scope="col">Fine-tuned Qwen</th></tr></thead><tbody>
              <tr><th scope="row">Answers with a valid citation</th><td>{data.peft.base_qwen.citation_coverage ?? "None"}%</td><td>{data.peft.peft_qwen.citation_coverage ?? "None"}%</td></tr>
              <tr><th scope="row">Questions answered</th><td>{data.peft.base_qwen.answered} of {data.peft.questions}</td><td>{data.peft.peft_qwen.answered} of {data.peft.questions}</td></tr>
              <tr><th scope="row">Average time</th><td>{data.peft.base_qwen.latency_s.toFixed(1)} s</td><td>{data.peft.peft_qwen.latency_s.toFixed(1)} s</td></tr>
            </tbody></table></div>
          ) : <p className="note">No results yet. They appear here after the adapter is trained and scripts/compare_peft.py has been run.</p>}
        </section>
      </div>
    </main>
  );
}

function Bars({ title, note, values, max, format }: { title: string; note: string; values: number[]; max: number; format: (x: number) => string }) {
  return (
    <section className="card">
      <h2>{title}</h2><p className="note">{note}</p>
      <dl className="bars">
        {values.map((x, i) => (
          <div key={NAMES[i]} className={i === 2 ? "key-row" : ""} title={`${NAMES[i]}: ${format(x)}`}><dt>{NAMES[i]}</dt><dd><span className="plot"><i style={{ width: `${(x / max) * 100}%` }} /></span><b>{format(x)}</b></dd></div>
        ))}
      </dl>
    </section>
  );
}

function QualityTable({ m }: { m: Metrics }) {
  const row = (name: string, v: number[] | undefined, digits: number) => v && (
    <tr key={name}><th scope="row">{name}</th>{v.map((x, i) => <td key={i}>{x.toFixed(digits)}</td>)}<td><Change by={v[2] - v[1]} digits={digits} /></td></tr>
  );
  return (
    <div className="scroll"><table>
      <thead><tr><th scope="col">Measure</th>{NAMES.map((x) => <th scope="col" key={x}>{x}</th>)}<th scope="col">Change from verification</th></tr></thead>
      <tbody>{QUALITY.map(([k, name]) => row(name, m[k], 3))}{row("Automatic revisions", m.revisions, 0)}{row("Questions not answered", m.abstained, 0)}</tbody>
    </table></div>
  );
}

function Change({ by, digits }: { by: number; digits: number }) {
  if (Math.abs(by) < 0.0005) return <span className="same">No change</span>;
  return <b>{by > 0 ? "+" : "−"}{Math.abs(by).toFixed(digits)}</b>;
}

function Questions({ set, run }: { set: SetName; run: string | null }) {
  const [items, setItems] = useState<EvalQuestion[]>([]);
  const [id, setId] = useState("");
  useEffect(() => { setItems([]); api.questions(set).then((r) => { setItems(r.questions); setId(r.questions[0]?.id ?? ""); }).catch(() => setItems([])); }, [set]);
  const { start, status } = useLab();
  const [error, setError] = useState("");
  const q = items.find((x) => x.id === id);
  const timed = items.filter((x) => x.results.agentic?.latency_s && x.results.verified?.latency_s);
  const max = Math.max(1, ...timed.map((x) => x.results.verified!.latency_s!));
  return (
    <section className="card wide">
      <h2>Where the extra time went, question by question</h2>
      {!run ? <p className="note">The saved answers are not in this copy of the project. They are created by scripts/compare_rag_pipelines.py and appear here once the run folder is committed under eval/results/pipeline_comparison.</p> : (
        <>
          <p className="note">The line runs from agentic RAG to the verified pipeline. Dark lines are questions the AI had to correct. Select one to read the three answers. Saved run {run}.</p>
          <ul className="strip">{timed.map((x) => { const a = x.results.agentic!.latency_s!, b = x.results.verified!.latency_s!, n = x.results.verified!.revisions; return (
            <li key={x.id}><button type="button" aria-pressed={x.id === id} onClick={() => setId(x.id)}><span>{x.question}</span><span className="rail-plot" title={`Agentic ${a.toFixed(1)} s, verified ${b.toFixed(1)} s`}><i className={n ? "revised" : ""} style={{ left: `${(a / max) * 100}%`, width: `${Math.max(0, (b - a) / max) * 100}%` }} /></span><b>{b.toFixed(1)} s</b><small>{x.results.verified!.abstained ? "No answer" : n ? `${n} ${n === 1 ? "revision" : "revisions"}` : "First draft passed"}</small></button></li>); })}</ul>
          {q && <p className="rerun"><b>{q.question}</b><button type="button" className="btn small" disabled={status?.phase !== "ready" || status.busy} onClick={() => start(q.question, "verified").catch((e: Error) => setError(e.message))}>Run it live</button>{error && <span className="form-error">{error}</span>}</p>}
          {q && <div className="three">{KEYS.map((k, i) => { const r = q.results[k]; return (
            <section key={k}><h3>{NAMES[i]}</h3>{r ? <>
              <p className="meta"><span>{r.latency_s?.toFixed(1)} s</span><span>{r.citations.length} {r.citations.length === 1 ? "citation" : "citations"}</span>{k !== "traditional" && <span>{r.retries} {r.retries === 1 ? "retry" : "retries"}</span>}{k === "verified" && <span>{r.revisions} {r.revisions === 1 ? "revision" : "revisions"}</span>}</p>
              <p className={r.abstained ? "three-text muted" : "three-text"}>{r.answer}</p>
              {r.scores && <p className="meta">{QUALITY.map(([key, name]) => r.scores![key] !== undefined && <span key={key}>{name} {r.scores![key]}</span>)}</p>}</> : <p className="note">No saved answer.</p>}
            </section>); })}</div>}
        </>
      )}
    </section>
  );
}
