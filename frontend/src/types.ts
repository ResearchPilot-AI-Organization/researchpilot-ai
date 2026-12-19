/** Shapes returned by the Python API (src/researchpilot/ui). */

export type Pipeline = "verified" | "agentic" | "traditional";
export type ModelChoice = "base" | "adapter";
export interface ModelOption { id: ModelChoice; name: string; available: boolean; problem: string | null }
export type Outcome = "approved" | "rejected" | "withheld" | "no_evidence" | "answered" | "direct" | "unclear";
export type RunStatus = "running" | "paused" | "done" | "error" | "interrupted";

export interface Limits {
  search_retries: number; ai_revisions: number; human_revisions: number;
  partial_score: number; sufficient_score: number; min_term_coverage: number; top_k: number;
}
export interface Status {
  phase: "snapshot" | "starting" | "index" | "model" | "ready" | "error";
  error: string | null; busy: boolean; model: string | null; adapter: string | null;
  active_model?: ModelChoice; models?: ModelOption[]; limits: Limits;
}
export interface Paper { id: string; title: string; domain: string; subtopic: string; url: string; month: string | null }
export interface Passage {
  rank: number; chunk_id: string; paper_id: string; title: string;
  page_start: number | null; page_end: number | null; domain: string | null; score: number | null;
}
export interface Evidence {
  marker: number; chunk_id: string; paper_id: string; title: string; text: string;
  pages: string; source_url: string | null; domain: string | null; score: number | null;
}
export interface Answer {
  query: string; answer: string; evidence: Evidence[];
  citations: { marker: number; title: string; paper_id: string; pages: string; reference: string }[];
  insufficient_evidence: boolean; model: string | null;
}
export interface RunSummary {
  id: string; question: string; pipeline: Pipeline; status: RunStatus;
  outcome: Outcome | null; model?: ModelChoice | null; created_at: number; elapsed_ms: number;
}
/** One recorded event. Node events carry the node's own output in `data`. */
export interface RunEvent {
  seq: number; type: "started" | "model" | "node" | "routed" | "draft" | "paused" | "resumed" | "completed" | "error";
  elapsed_ms: number; node?: string; phase?: "start" | "end"; nested?: boolean; parent?: string | null; interrupted?: boolean; ms?: number;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  data?: any; [key: string]: any;
}
export type Vec3 = [number, number, number];
export interface Space { explained: number; points: { id: string; at: Vec3; passages: number }[] }
export interface PaperDetail { passages: { chunk_id: string; text: string; page: number | null }[]; related: { paper_id: string; score: number }[] }
export interface SearchResult { query: string; ms: number; position: Vec3 | null; passages: (Passage & { text: string })[] }
export type Metrics = Record<string, number[]>;
export interface PeftSide { answered: number; latency_s: number; citation_coverage: number | null }
export interface Evaluation {
  sets: Record<"standard" | "hard" | "external", Metrics>;
  runs: Record<"standard" | "hard", string | null>;
  peft: { run: string; questions: number; base_qwen: PeftSide; peft_qwen: PeftSide } | null;
}
export interface QuestionResult {
  answer: string; latency_s: number | null; citations: { marker: number; title: string; pages: string }[];
  abstained: boolean; revisions: number; retries: number; scores: Record<string, number> | null;
}
export interface EvalQuestion { id: string; question: string; domain: string; results: Partial<Record<Pipeline, QuestionResult>> }
