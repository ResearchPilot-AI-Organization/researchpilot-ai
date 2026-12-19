import type { Paper } from "../types";

const TOPICS = [
  { domain: "LLM", name: "Large language models", tone: "llm" },
  { domain: "RAG", name: "Retrieval-augmented generation", tone: "rag" },
  { domain: "Agentic AI", name: "Agentic AI", tone: "agent" },
];

/** The scope of the collection, in the same colours as the paper map. Counts come from the index. */
export function Topics({ papers }: { papers: Paper[] }) {
  return (
    <ul className="topics" aria-label="Topics covered">
      {TOPICS.map((t) => (
        <li key={t.domain}><i className={t.tone} aria-hidden="true" /><b>{t.name}</b>{papers.length > 0 && <span>{papers.filter((p) => p.domain === t.domain).length} papers</span>}</li>
      ))}
    </ul>
  );
}
