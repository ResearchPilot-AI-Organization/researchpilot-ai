import type { ReactNode } from "react";
import { SNAPSHOT } from "../api";
import { useLab } from "../lab";
import { runLabel } from "../run";
import type { Status } from "../types";
import { Icon, Logo, type IconName } from "./Icons";

export const WORKSPACES: { page: IconName; name: string; about: string }[] = [
  { page: "studio", name: "Research Studio", about: "Ask a question and get an answer with numbered citations you can open and check." },
  { page: "observatory", name: "Agent Observatory", about: "Watch the workflow run, then replay it step by step with every decision and timing." },
  { page: "evidence", name: "Evidence Explorer", about: "Search all 162 papers by meaning, see how they relate, and read the indexed passages." },
  { page: "verification", name: "Verification Inspector", about: "See what the checker rejected and exactly what changed between drafts." },
  { page: "review", name: "Human Review", about: "Approve, reject or request changes. Nothing is final without a person." },
  { page: "evaluation", name: "Evaluation Lab", about: "Compare traditional, agentic and verified RAG on 41 questions." },
];
const PHASE: Record<Status["phase"], string> = {
  snapshot: "Recorded runs only", starting: "Starting", index: "Opening the paper index", model: "Loading the language model", ready: "Ready", error: "Not available",
};

export function Shell({ page, id, children }: { page: string; id?: string; children: ReactNode }) {
  const { status, offline, runs } = useLab();
  const waiting = runs.filter((r) => r.status === "paused").length;
  const perRun = ["observatory", "verification", "review"].includes(page);
  return (
    <div className="shell">
      <aside className="rail">
        <a className="brand" href="#/"><Logo />ResearchPilot</a>
        {!SNAPSHOT && <a className="new" href="#/studio"><Icon name="plus" />New question</a>}
        <nav aria-label="Workspaces">
          {WORKSPACES.map((w) => (
            <a key={w.page} href={`#/${w.page}`} aria-current={w.page === page ? "page" : undefined}>
              <Icon name={w.page} /><span>{w.name}</span>{w.page === "review" && waiting > 0 && <b aria-label={`${waiting} waiting`}>{waiting}</b>}
            </a>
          ))}
        </nav>
        {runs.length > 0 && (
          <div className="recent">
            <h2>Runs</h2>
            <ul>{runs.slice(0, 12).map((r) => (
              <li key={r.id}><a href={`#/${perRun ? page : "studio"}/${r.id}`} aria-current={r.id === id ? "true" : undefined}><i className={tone(r.status, r.outcome)} aria-hidden="true" /><span>{r.question}<small>{runLabel(r)}{r.model === "adapter" && ", adapter"}</small></span></a></li>
            ))}</ul>
          </div>
        )}
        <div className="engine">
          <i className={status?.phase === "ready" ? "ok" : status?.phase === "error" ? "bad" : "wait"} aria-hidden="true" />
          <span>{status ? (status.busy ? "Working on a question" : PHASE[status.phase]) : "Connecting"}
            <small>{status?.model ? `${status.model.split("/").pop()}${status.active_model === "adapter" ? ", with adapter" : ", base model"}` : SNAPSHOT ? "Made with a local model" : "Runs on this computer"}</small></span>
        </div>
      </aside>
      <div className="workspace">
        {offline && <p className="alert" role="alert">The ResearchPilot server is not responding. Check that it is still running in the terminal.</p>}
        {status?.phase === "error" && <p className="alert" role="alert">The research engine could not start. {status.error}</p>}
        {children}
      </div>
    </div>
  );
}

export function tone(status: string, outcome: string | null): string {
  if (status === "paused") return "t-human";
  if (status === "running") return "t-live";
  if (outcome === "approved") return "t-good";
  if (status === "error" || outcome === "withheld" || outcome === "rejected") return "t-stop";
  return "t-plain";
}
