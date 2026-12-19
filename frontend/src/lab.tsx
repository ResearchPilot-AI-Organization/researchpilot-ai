import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, follow } from "./api";
import { buildView, type View } from "./run";
import type { ModelChoice, Paper, Pipeline, RunEvent, RunSummary, Space, Status } from "./types";

/** Data shared by every workspace: engine status, papers, the paper map and all runs. */
interface Lab {
  status: Status | null; offline: boolean; papers: Paper[]; space: Space | null; runs: RunSummary[];
  refresh: () => Promise<void>; start: (question: string, pipeline: Pipeline, model?: ModelChoice) => Promise<void>;
}
const LabContext = createContext<Lab | null>(null);
export const useLab = () => useContext(LabContext)!;

export function LabProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [offline, setOffline] = useState(false);
  const [papers, setPapers] = useState<Paper[]>([]);
  const [space, setSpace] = useState<Space | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const refresh = useCallback(async () => {
    try {
      const [s, r] = await Promise.all([api.status(), api.runs()]);
      setStatus(s); setRuns(r); setOffline(false);
    } catch { setOffline(true); }
  }, []);
  useEffect(() => {
    void refresh();
    const t = setInterval(refresh, 2000);
    return () => clearInterval(t);
  }, [refresh]);
  useEffect(() => { api.corpus().then(setPapers).catch(() => setOffline(true)); }, []);
  const indexOpen = !!status && !["starting", "index"].includes(status.phase);
  useEffect(() => { if (indexOpen) api.space().then(setSpace).catch(() => setSpace(null)); }, [indexOpen]);
  const start = useCallback(async (question: string, pipeline: Pipeline, model: ModelChoice = "base") => {
    const run = await api.start(question, pipeline, model);
    void refresh();
    location.hash = `#/studio/${run.id}`;
  }, [refresh]);
  const value = useMemo(() => ({ status, offline, papers, space, runs, refresh, start }), [status, offline, papers, space, runs, refresh, start]);
  return <LabContext.Provider value={value}>{children}</LabContext.Provider>;
}

/** Follow one run. The view is rebuilt from recorded events only. */
export function useRun(id: string | undefined): { events: RunEvent[]; view: View; lost: boolean; elapsed: number; decide: (b: Parameters<typeof api.resume>[1]) => Promise<void> } {
  const { refresh, runs } = useLab();
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [lost, setLost] = useState(false);
  const [live, setLive] = useState(0);
  const clock = useRef(0);
  useEffect(() => {
    setEvents([]); setLost(false);
    if (!id) return;
    return follow(id, (e) => {
      clock.current = performance.now();
      setEvents((old) => (e.seq < old.length ? old : [...old, e]));
      if (e.type !== "node") void refresh();
    }, setLost);
  }, [id, refresh]);
  const interrupted = runs.find((r) => r.id === id)?.status === "interrupted";
  const view = useMemo(() => buildView(events, interrupted), [events, interrupted]);
  useEffect(() => {
    if (view.status !== "running" || !events.length) { setLive(0); return; }
    const t = setInterval(() => setLive(performance.now() - clock.current), 100);
    return () => clearInterval(t);
  }, [view.status, events.length]);
  const decide = useCallback(async (body: Parameters<typeof api.resume>[1]) => { await api.resume(id!, body); }, [id]);
  return { events, view, lost, elapsed: view.elapsed + live, decide };
}
