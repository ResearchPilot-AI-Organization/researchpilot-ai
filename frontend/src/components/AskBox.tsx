import { useState } from "react";
import type { Pipeline, Status } from "../types";

const MODES: { id: Pipeline; label: string }[] = [
  { id: "verified", label: "Verified, with your review" },
  { id: "agentic", label: "Agentic, no verification" },
  { id: "traditional", label: "Traditional, single search" },
];

export function AskBox({ status, onStart, compact, value, onValue }: {
  status: Status | null; onStart: (q: string, p: Pipeline) => Promise<void>; compact?: boolean; value: string; onValue: (v: string) => void;
}) {
  const [mode, setMode] = useState<Pipeline>("verified");
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const loading = !status || status.phase !== "ready";
  const submit = async () => {
    if (!value.trim() || loading || sending) return;
    setSending(true); setError("");
    try { await onStart(value, mode); onValue(""); } catch (e) { setError((e as Error).message); } finally { setSending(false); }
  };
  return (
    <form className={compact ? "ask compact" : "ask"} onSubmit={(e) => { e.preventDefault(); void submit(); }}>
      <label className="sr" htmlFor="question">Research question</label>
      <textarea id="question" rows={compact ? 1 : 2} maxLength={1000} value={value} placeholder={compact ? "Ask another question" : "Ask about LLMs, RAG or agentic AI"}
        onChange={(e) => onValue(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void submit(); } }} />
      <div className="ask-row">
        <label className="mode">Answer mode
          <select value={mode} onChange={(e) => setMode(e.target.value as Pipeline)}>
            {MODES.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
        </label>
        <button className="btn human" disabled={loading || sending || !value.trim()}>
          {!status ? "Connecting" : status.phase === "error" ? "Not available" : loading ? "Loading model" : "Start research"}
        </button>
      </div>
      {error && <p className="form-error" role="alert">{error}</p>}
    </form>
  );
}
