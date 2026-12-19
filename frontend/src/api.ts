import type { Evaluation, EvalQuestion, ModelChoice, Paper, PaperDetail, Pipeline, RunEvent, RunSummary, SearchResult, Space, Status } from "./types";

/** The exported website has no server: it reads recorded files instead (scripts/export_site.py). */
export const SNAPSHOT = (window as unknown as { RP_SNAPSHOT?: boolean }).RP_SNAPSHOT === true;

async function request<T>(path: string, body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(SNAPSHOT ? `${path.replace("/api/", "snapshot/")}.json` : path, body === undefined ? undefined : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The ResearchPilot server is not responding. Check that it is still running in the terminal.");
  }
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new Error(typeof data?.detail === "string" ? data.detail : `The request failed (${res.status}).`);
  return data as T;
}

export const api = {
  status: () => request<Status>("/api/status"),
  corpus: () => request<Paper[]>("/api/corpus"),
  space: () => request<Space | null>("/api/space"),
  paper: (id: string) => request<PaperDetail>(`/api/papers/${id}`),
  search: (q: string, domain: string) => request<SearchResult>(`/api/search?q=${encodeURIComponent(q)}${domain ? `&domain=${encodeURIComponent(domain)}` : ""}`),
  runs: () => request<RunSummary[]>("/api/runs"),
  start: (question: string, pipeline: Pipeline, model: ModelChoice) => request<RunSummary>("/api/runs", { question, pipeline, model }),
  resume: (id: string, body: { action?: string; feedback?: string; reply?: string }) =>
    request<RunSummary>(`/api/runs/${id}/resume`, body),
  evaluation: () => request<Evaluation>("/api/evaluation"),
  questions: (set: string) => request<{ run: string | null; questions: EvalQuestion[] }>(`/api/evaluation/${set}`),
};

/** Follow a run live. The browser reconnects by itself and the server continues after the last event. */
export function follow(id: string, onEvent: (e: RunEvent) => void, onLost: (lost: boolean) => void): () => void {
  if (SNAPSHOT) {
    request<RunEvent[]>(`/api/runs/${id}`).then((all) => all.forEach(onEvent)).catch(() => onLost(true));
    return () => {};
  }
  const source = new EventSource(`/api/runs/${id}/events`);
  source.onopen = () => onLost(false);
  source.onmessage = (m) => onEvent(JSON.parse(m.data));
  source.addEventListener("end", () => source.close());
  source.onerror = () => onLost(true);
  return () => source.close();
}
