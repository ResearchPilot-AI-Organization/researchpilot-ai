import { useState } from "react";
import type { ModelChoice, Pipeline, Status } from "../types";

const MODES: { id: Pipeline; label: string }[] = [
  { id: "verified", label: "Verified, with your review" },
  { id: "agentic", label: "Agentic, no verification" },
  { id: "traditional", label: "Traditional, single search" },
];

export function AskBox({ status, onStart, compact, value, onValue }: {
  status: Status | null; onStart: (q: string, p: Pipeline, m: ModelChoice) => Promise<void>; compact?: boolean; value: string; onValue: (v: string) => void;
}) {
  const [mode, setMode] = useState<Pipeline>("verified");
  const [model, setModel] = useState<ModelChoice>("base");   // the base model is the default: better grounding in our evaluation
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const loading = !status || status.phase !== "ready";
  const adapter = status?.models?.find((m) => m.id === "adapter");
  const submit = async () => {
    if (!value.trim() || loading || sending) return;
    setSending(true); setError("");
    try { await onStart(value, mode, model); onValue(""); } catch (e) { setError((e as Error).message); } finally { setSending(false); }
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
        <label className="mode">Model
          <select value={model} onChange={(e) => setModel(e.target.value as ModelChoice)}>
            <option value="base">Base Qwen2.5-3B (recommended)</option>
            <option value="adapter" disabled={!adapter?.available}>{adapter && !adapter.available ? "Fine-tuned adapter (not installed)" : "Fine-tuned (QLoRA adapter)"}</option>
          </select>
        </label>
        <button className="btn human" disabled={loading || sending || !value.trim()}>
          {!status ? "Connecting" : status.phase === "error" ? "Not available" : loading ? "Loading model" : "Start research"}
        </button>
      </div>
      {model === "adapter" && <p className="model-note">In our evaluation the adapter refused more often and gave fewer grounded answers than the base model. The first question with it takes longer to start.</p>}
      {adapter && !adapter.available && !compact && <p className="model-note">Fine-tuned model not available: {adapter.problem}</p>}
      {error && <p className="form-error" role="alert">{error}</p>}
    </form>
  );
}
