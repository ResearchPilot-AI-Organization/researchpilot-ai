/**
 * Turns the recorded events of a run into what the screen shows.
 * Every station, loop, counter and explanation is derived from an event the backend emitted.
 */
import type { Answer, Limits, Outcome, Passage, Pipeline, RunEvent, RunStatus, Vec3 } from "./types";

export type StationId = "route" | "search" | "grade" | "rewrite" | "select" | "write" | "verify" | "revise"
  | "review" | "change" | "final";
export type StationState = "idle" | "active" | "done" | "human" | "final" | "stopped" | "missing";
export interface Station { state: StationState; note: string }
export interface Version {
  label: string; text: string | null; verdict: "passed" | "failed" | "unchecked"; feedback: string[]; by: "ai" | "human" | "first";
}
/** One recorded node execution, for the trace view. */
export interface Span { seq: number; node: string; parent: string | null; station: StationId | null; start: number; ms: number; running: boolean; model: boolean; data: unknown }
export interface Step { station: StationId; title: string; detail: string; start: number; ms: number; loop: boolean }
export interface Attempt { query: string; grade?: string; score?: number; feedback?: string; passages: Passage[]; position: Vec3 | null }

export interface View {
  /** The model that really answered, as reported by the loaded network. Empty for older runs. */
  modelUsed: string;
  question: string; firstAsked: string; pipeline: Pipeline; limits: Limits | null;
  query: string; route: string | null; routeReason: string | null; routeSource: string | null;
  stations: Record<StationId, Station>; current: StationId | null;
  status: RunStatus; outcome: Outcome | null; error: string | null;
  pause: "review" | "clarification" | null; clarification: string;
  attempts: Attempt[]; evidenceStatus: string | null; passages: Passage[];
  answer: Answer | null; versions: Version[]; directAnswer: string;
  checks: { passed: boolean; feedback: string[]; ruleFailure: boolean; error: string | null }[];
  counts: { retries: number; ai: number; human: number };
  decisions: { action: string; feedback: string }[]; steps: Step[]; spans: Span[]; elapsed: number; withheldReason: string;
}

const NODE_STATION: Record<string, StationId> = {
  route_query: "route", clarify: "route", answer_general: "route", decline: "route",
  retrieve: "search", evaluate_retrieval: "grade", rewrite_query: "rewrite", finalize_retrieval: "select", generate: "write",
  verify: "verify", revise: "revise", human_review: "review", revise_with_feedback: "change",
};

export function stationOf(e: RunEvent): StationId | null {
  return NODE_STATION[e.node ?? ""] ?? null;
}

const GRADE: Record<string, string> = { sufficient: "Strong", partial: "Usable", insufficient: "Too weak" };
export const gradeName = (g?: string | null) => (g ? GRADE[g] ?? g : "");
export const seconds = (ms: number) => (ms < 100 ? `${Math.max(ms, 0).toFixed(ms < 10 ? 1 : 0)} ms` : `${(ms / 1000).toFixed(1)} s`);
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

export function buildView(events: RunEvent[], interrupted = false): View {
  const idle = (): Station => ({ state: "idle", note: "" });
  const v: View = {
    modelUsed: "", question: "", firstAsked: "", pipeline: "verified", limits: null, query: "", route: null, routeReason: null, routeSource: null,
    stations: {
      route: idle(), search: idle(), grade: idle(), rewrite: idle(), select: idle(), write: idle(), verify: idle(),
      revise: idle(), review: idle(), change: idle(), final: idle(),
    },
    current: null, status: "running", outcome: null, error: null, pause: null, clarification: "",
    attempts: [], evidenceStatus: null, passages: [], answer: null, versions: [], directAnswer: "", checks: [],
    counts: { retries: 0, ai: 0, human: 0 }, decisions: [], steps: [], spans: [], elapsed: 0, withheldReason: "",
  };
  const s = v.stations;
  const setAnswer = (a: Answer) => { v.answer = a; };

  for (const e of events) {
    v.elapsed = e.elapsed_ms;
    if (e.type === "started") {
      v.question = e.question; v.pipeline = e.pipeline; v.limits = e.limits;
      if (e.pipeline !== "verified") s.route = { state: "missing", note: "Not used" };
    } else if (e.type === "model") {
      v.modelUsed = `${String(e.name).split("/").pop()}, ${e.active === "adapter" ? "with adapter" : "base"}`;
    } else if (e.type === "draft") {
      setAnswer(e.response);
    } else if (e.type === "error") {
      v.status = "error"; v.error = e.message;
      if (v.current) s[v.current] = { state: "stopped", note: "Failed" };
      v.current = null;
    } else if (e.type === "paused") {
      v.status = "paused"; v.current = null; v.pause = e.kind as "review" | "clarification";
      if (e.kind === "clarification") {
        v.clarification = e.question; s.route = { state: "human", note: "Needs your reply" };
      } else {
        setAnswer(e.response);
        v.counts.ai = e.ai_revisions; v.counts.human = e.human_revisions;
        const last = v.versions.findLast((x) => x.by === "human") ?? v.versions.at(-1);
        if (last && last.text === null) last.text = e.response.answer;
        s.review = { state: "human", note: "Waiting for you" };
      }
    } else if (e.type === "resumed") {
      v.status = "running"; v.pause = null;
      v.decisions.push({ action: e.action, feedback: e.feedback });
    } else if (e.type === "completed") {
      v.status = "done"; v.outcome = e.outcome; v.current = null;
      if (e.response) setAnswer(e.response);
      if (e.ai_revisions !== undefined) { v.counts.ai = e.ai_revisions; v.counts.human = e.human_revisions; }
      finish(v, e);
    } else if (e.type === "node") {
      const id = stationOf(e);
      if (e.phase === "start") {
        v.spans.push({ seq: e.seq, node: e.node!, parent: e.parent ?? null, station: id, start: e.elapsed_ms, ms: 0, running: true,
          model: false, data: null });
        if (!id) continue;
        v.current = id;
        s[id] = { state: "active", note: "Working" };
        if (id === "change") v.versions.push({ label: "After your changes", text: null, verdict: "unchecked", feedback: [], by: "human" });
        continue;
      }
      const d = e.data ?? {};
      const span = v.spans.findLast((x) => x.running && x.node === e.node);
      if (span) { span.running = false; span.ms = e.ms ?? 0; span.data = d; span.model = usedModel(e.node!, d); }
      if (v.current === id) v.current = null;
      if (!id) continue;
      let detail = "";
      let loop = false;
      let note = "";
      if (id === "route") {
        if (d.route) { v.route = d.route; v.routeReason = d.reason; v.routeSource = d.source; }
        if (e.node === "clarify" && !e.interrupted && d.question) { v.firstAsked = v.question; v.question = d.question; }
        note = ROUTES[v.route ?? ""] ?? "Routed";
        detail = e.node === "clarify" ? (e.interrupted ? "Paused to ask you for a detail" : `Continued with: “${d.question}”`)
          : e.node === "route_query" ? `${note}: ${d.reason}` : "Replied without searching the papers";
      }
      if (id === "search") {
        v.attempts.push({ query: d.query, passages: d.passages, position: d.position ?? null });
        v.passages = d.passages;
        loop = v.attempts.length > 1;
        note = plural(v.attempts.length, "search").replace("searchs", "searches");
        detail = `${plural(d.passages.length, "passage")} for “${d.query}”`;
      }
      if (id === "grade") {
        const a = v.attempts.at(-1);
        if (a) { a.grade = d.grade; a.score = d.score; a.feedback = d.feedback; }
        note = `${gradeName(d.grade)}, ${Number(d.score).toFixed(2)}`;
        detail = `${gradeName(d.grade)}: ${d.feedback}`;
      }
      if (id === "rewrite") { v.counts.retries = d.retry; v.query = d.query; loop = true; note = plural(d.retry, "retry").replace("retrys", "retries"); detail = `New query: “${d.query}”`; }
      if (id === "select") { v.evidenceStatus = d.evidence_status; v.passages = d.passages; note = plural(d.passages.length, "passage"); detail = `${note} kept, evidence ${gradeName(d.evidence_status).toLowerCase()}`; }
      if (id === "write") {
        if (d.abstained) { s.write = idle(); detail = "Skipped: not enough evidence to answer"; }
        else {
          v.versions.push({ label: "First draft", text: d.answer, verdict: "unchecked", feedback: [], by: "first" });
          note = seconds(e.ms ?? 0); detail = `Draft of ${d.answer.split(/\s+/).length} words`;
        }
      }
      if (id === "verify") {
        if (d.abstained) { s.verify = idle(); continue; }
        const ruleFailure = (d.rule_issues ?? []).length > 0;
        v.checks.push({ passed: d.passed, feedback: d.feedback ?? [], ruleFailure, error: d.error });
        const last = v.versions.at(-1);
        if (last) { last.verdict = d.passed ? "passed" : "failed"; last.feedback = d.error ? [d.error] : d.feedback ?? []; }
        loop = v.checks.length > 1;
        note = d.passed ? "Passed" : d.error ? "Check failed to run" : "Found problems";
        detail = d.passed ? "Passed" : (d.error ?? (d.feedback ?? []).join(" "));
      }
      if (id === "revise") {
        loop = true; v.counts.ai = d.revision;
        if (!d.error) v.versions.push({ label: `AI revision ${d.revision}`, text: d.answer, verdict: "unchecked", feedback: [], by: "ai" });
        note = plural(d.revision, "revision"); detail = d.error ?? "Rewrote the draft using the feedback";
      }
      if (id === "change") { loop = true; v.counts.human = d.human_revision_count ?? v.counts.human; note = `${v.counts.human} used`; detail = "Applied your feedback and checked the result"; }
      if (id === "review") { note = e.interrupted ? "Waiting for you" : REVIEWED[d.review_status] ?? ""; detail = e.interrupted ? "Paused for your decision" : `Resumed: ${note.toLowerCase()}`; }
      if (!(id === "write" && d.abstained)) s[id] = { state: id === "review" || id === "change" ? "human" : "done", note };
      const ms = e.ms ?? 0;
      v.steps.push({ station: id, title: STATION_NAMES[id], detail, start: Math.max(0, e.elapsed_ms - ms), ms, loop });
    }
  }
  if (interrupted && (v.status === "paused" || v.status === "running")) {
    v.status = "interrupted"; v.pause = null; v.current = null;
    for (const x of Object.values(s)) if (x.state === "active") x.state = "stopped";
  }
  return v;
}

function finish(v: View, e: RunEvent) {
  const s = v.stations;
  switch (v.outcome) {
    case "approved": s.review.note = "Approved"; s.final = { state: "final", note: "Released" }; break;
    case "rejected": s.review.note = "Rejected"; s.final = { state: "idle", note: "Not released" }; break;
    case "withheld":
      s.final = { state: "idle", note: "Not released" };
      v.withheldReason = e.error || v.checks.at(-1)?.feedback.join(" ") || v.checks.at(-1)?.error || "";
      break;
    case "answered": s.final = { state: "done", note: "Not reviewed" }; break;
    case "unclear": s.route.note = "Still unclear"; break;
    case "direct": v.directAnswer = e.answer; v.route = e.route; break;
  }
}

const REVIEWED: Record<string, string> = { approved: "Approved", rejected: "Rejected", changes_requested: "Changes requested" };
export const ROUTES: Record<string, string> = {
  research: "Research", general: "General question", ambiguous: "Needs clarification", out_of_scope: "Out of scope",
};
export const STATION_NAMES: Record<StationId, string> = {
  route: "Route", search: "Search", grade: "Grade evidence", rewrite: "Rewrite query", select: "Select evidence",
  write: "Write draft", verify: "Verify", revise: "AI revision", review: "Your review", change: "Your changes", final: "Final answer",
};

/** Plain-language explanation of one station, built from the run's own numbers. */
export function explain(v: View, id: StationId): { title: string; why: string; facts: [string, string][] } {
  const L = v.limits;
  const first = v.attempts[0];
  const last = v.attempts.at(-1);
  const checks = v.checks;
  const notReached = { title: `${STATION_NAMES[id]}: not reached`, why: "This run has not been through this step.", facts: [] as [string, string][] };
  if (v.stations[id].state === "idle" && id !== "final") {
    if (id === "rewrite" && last?.grade) return { title: "No rewrite was needed", why: "The first search passed the evidence check, so the run went straight on.", facts: [["Retries used", `0 of ${L?.search_retries}`]] };
    if (id === "revise" && checks.length) return { title: "No automatic revision was needed", why: "The draft passed its first check.", facts: [["AI revisions used", `0 of ${L?.ai_revisions}`]] };
    return notReached;
  }
  switch (id) {
    case "route":
      return v.stations.route.state === "missing"
        ? { title: "Routing is not used in this mode", why: "The comparison modes send every question straight to the paper search.", facts: [] }
        : { title: `Sent to: ${ROUTES[v.route ?? ""] ?? "deciding"}`, why: v.route === "research" ? "The question is about a topic in the paper collection, so it needs evidence." : v.route === "ambiguous" ? "The question is too vague to search for, so the run pauses and asks." : v.route ? "This question does not need the paper collection, so nothing was searched." : "Deciding what kind of question this is.",
            facts: [...(v.routeReason ? [["Reason", v.routeReason] as [string, string]] : []), ...(v.routeSource ? [["Decided by", v.routeSource === "llm" ? "Qwen" : v.routeSource === "rules" ? "Routing rules" : "Safe default"] as [string, string]] : [])] };
    case "search":
      if (v.current === "search" && v.counts.retries) {
        return { title: "Searching again with the new query", why: "The first results were too weak, so the agent looped back.",
          facts: [["New query", v.query], ["Retries used", `${v.counts.retries} of ${L?.search_retries}`]] };
      }
      return {
        title: v.attempts.length > 1 ? `Searched ${v.attempts.length} times` : "Searched the paper collection",
        why: v.attempts.length > 1 ? "Earlier results were too weak, so the search ran again with a rewritten query." : "The question was compared with every indexed passage by meaning.",
        facts: [["Latest query", last?.query ?? "Searching"], ["Passages per search", String(L?.top_k ?? "")]],
      };
    case "grade": {
      const weak = first?.grade === "insufficient";
      const coverage = last?.feedback?.match(/coverage=(\d+%)/)?.[1];
      const missing = last?.feedback?.match(/missing terms: (.*)$/)?.[1];
      return {
        title: !last?.grade ? "Checking the evidence" : last.grade === "insufficient" ? "The evidence was too weak" : weak ? "The first search fell short, a retry fixed it" : "The evidence was good enough to continue",
        why: `A best match under ${L?.partial_score} is too weak and triggers a rewrite. From ${L?.sufficient_score}, with enough of your terms covered, it counts as strong.`,
        facts: [
          ...v.attempts.filter((a) => a.grade).map((a, i): [string, string] => [`Search ${i + 1}`, `${gradeName(a.grade)}, ${a.score?.toFixed(2)}`]),
          ...(coverage ? [["Terms covered", coverage] as [string, string]] : []),
          ...(missing ? [["Terms not found", missing] as [string, string]] : []),
        ],
      };
    }
    case "rewrite":
      return { title: "The query was rewritten", why: "Your question stays unchanged. Only the text sent to the search index is expanded.",
        facts: [["Retries used", `${v.counts.retries} of ${L?.search_retries}`], ["New query", v.query]] };
    case "select":
      return { title: v.attempts.length > 1 ? "Results from all searches were merged" : "The best passages were kept",
        why: v.attempts.length > 1 ? "Passages are ranked across all attempts, so good early results are not lost." : "These passages are the only material the model may use.",
        facts: [["Evidence", gradeName(v.evidenceStatus)], ["Passages", String(v.passages.length)], ["Papers", String(new Set(v.passages.map((p) => p.paper_id)).size)]] };
    case "write":
      return { title: "Drafted from the selected passages", why: "The model is told to cite a numbered passage for each claim and to use nothing else.",
        facts: [["Model", v.modelUsed || (v.answer?.model?.split("/").pop() ?? "Writing")], ...(v.steps.some((x) => x.station === "write") ? [["Time", seconds(v.steps.find((x) => x.station === "write")!.ms)] as [string, string]] : [])] };
    case "verify": {
      const c = v.current === "verify" ? undefined : checks.at(-1);
      return { title: !c ? "Checking the draft" : c.passed ? (checks.length > 1 ? `Passed on check ${checks.length}` : "The draft passed") : "The draft has problems",
        why: "Citation rules run first. If they pass, the model rereads the draft against the evidence.",
        facts: checks.map((x, i): [string, string] => [`Check ${i + 1}`, x.passed ? "Passed" : `${x.ruleFailure ? "Citation rule" : "Rereading"}: ${x.error ?? x.feedback.join(" ")}`]).slice(-3) };
    }
    case "revise": {
      const failed = checks.filter((c) => !c.passed).at(-1);
      return { title: "The AI corrected its own draft", why: "The verifier’s feedback went back to the model, with the same evidence.",
        facts: [["AI revisions used", `${v.counts.ai} of ${L?.ai_revisions}`], ...(failed ? [["Feedback", failed.feedback.join(" ")] as [string, string]] : [])] };
    }
    case "review":
      return v.pause === "review"
        ? { title: "The run is paused until you decide", why: "LangGraph has saved the state. Nothing is released as final without your approval.", facts: [["Your changes used", `${v.counts.human} of ${L?.human_revisions}`]] }
        : { title: `The run resumed: ${v.stations.review.note.toLowerCase()}`, why: "It continued from the exact point where it paused.", facts: v.decisions.slice(-1).filter((d) => d.feedback).map((d): [string, string] => ["Your feedback", d.feedback]) };
    case "change":
      return { title: "Your feedback sent the draft round again", why: "The changed draft is verified again before it returns to you.",
        facts: [["Your changes used", `${v.counts.human} of ${L?.human_revisions}`], ...v.decisions.filter((d) => d.action === "request_changes").slice(-1).map((d): [string, string] => ["You asked", d.feedback])] };
    case "final":
      return v.outcome === "approved" ? { title: "Released with your approval", why: "AI verified, then approved by a person.", facts: [["Processing time", seconds(v.elapsed)]] }
        : v.outcome === "answered" ? { title: "Answered without review", why: "This comparison mode has no verification and no human approval.", facts: [["Processing time", seconds(v.elapsed)]] }
        : { title: "Nothing has been released", why: "Only an approved draft becomes a final answer.", facts: [] };
  }
}

/** The station worth explaining when the user has not picked one. */
export function focusStation(v: View): StationId {
  if (v.current) return v.current;
  if (v.pause === "clarification") return "route";
  if (v.pause === "review") return "review";
  if (v.outcome === "no_evidence") return v.stations.grade.state === "idle" ? "search" : "grade";
  if (v.outcome === "withheld") return "verify";
  if (v.outcome === "direct" || v.outcome === "unclear") return "route";
  if (v.outcome) return "final";
  return v.steps.at(-1)?.station ?? "route";
}

/** True when the node called the language model, judged from its own output. */
function usedModel(node: string, d: Record<string, unknown>): boolean {
  if (node === "generate") return !d.abstained;
  if (node === "verify") return d.semantic_checked === true;
  if (node === "route_query") return d.source === "llm";
  return node === "revise" || node === "revise_with_feedback";
}

/** Dotted names as LangGraph reports them, with a plain explanation. */
export const NODE_INFO: Record<string, string> = {
  route_query: "Decides what kind of question this is", clarify: "Asks the user for a missing detail",
  answer_general: "Replies without the paper collection", decline: "Declines an unrelated question",
  retrieve: "Searches the passage index", evaluate_retrieval: "Grades the evidence", rewrite_query: "Expands the search query",
  finalize_retrieval: "Merges searches and selects passages", generate: "Writes a cited draft", verify_answer: "Runs the verification graph",
  verify: "Checks citations, then rereads the draft", revise: "Corrects the draft from feedback", human_review: "Pauses for a person",
  revise_with_feedback: "Applies the person's changes, then verifies", finish: "Decides what is released",
};

export const OUTCOMES: Record<Outcome, string> = {
  approved: "Approved", rejected: "Rejected", withheld: "Withheld", no_evidence: "Not enough evidence",
  answered: "Not reviewed", direct: "Answered directly", unclear: "Question unclear",
};
export const runLabel = (r: { status: RunStatus; outcome: Outcome | null }) =>
  r.status === "paused" ? "Waiting for you" : r.status === "running" ? "Running" : r.status === "error" ? "Failed"
    : r.status === "interrupted" ? "Not finished" : OUTCOMES[r.outcome!];
