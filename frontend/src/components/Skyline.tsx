import { useMemo, useState } from "react";
import type { Paper } from "../types";

const DOMAINS = [["LLM", "LLMs"], ["RAG", "RAG"], ["Agentic AI", "Agentic AI"]] as const;
const slug = (d: string) => (d === "LLM" ? "llm" : d === "RAG" ? "rag" : "agent");

/** Every indexed paper as one sheet, stacked by publication quarter. Retrieved papers light up. */
export function Skyline({ papers, lit, compact }: { papers: Paper[]; lit?: Map<string, number>; compact?: boolean }) {
  const [hover, setHover] = useState<Paper | null>(null);
  const columns = useMemo(() => {
    const keys = ["Before 2022"];
    for (let y = 2022; y <= 2026; y++) for (let q = 1; q <= 4; q++) keys.push(`${y} Q${q}`);
    const map = new Map<string, Paper[]>(keys.map((k) => [k, []]));
    for (const p of papers) {
      const [y, m] = (p.month ?? "2021-01").split("-").map(Number);
      const key = y < 2022 ? keys[0] : `${y} Q${Math.ceil(m / 3)}`;
      (map.get(key) ?? map.get(keys[0])!).push(p);
    }
    for (const list of map.values()) list.sort((a, b) => slug(a.domain).localeCompare(slug(b.domain)));
    return [...map];
  }, [papers]);
  const anyLit = !!lit?.size;
  return (
    <figure className={`skyline${compact ? " compact" : ""}${anyLit ? " searching" : ""}`}>
      <figcaption>
        {hover ? <span className="paper-name">{hover.title}</span>
          : compact ? <span>{anyLit ? `${lit!.size} of ${papers.length} papers retrieved` : `${papers.length} papers in the collection`}</span>
          : <><span>{papers.length || ""} papers by publication date</span>
            {DOMAINS.map(([id, name]) => <span key={id} className="key"><i className={slug(id)} />{name}</span>)}</>}
      </figcaption>
      <div className="stacks" onMouseLeave={() => setHover(null)}>
        {columns.map(([key, list]) => (
          <div className="stack" key={key}>
            <div className="sheets">
              {list.map((p) => (
                <a key={p.id} href={p.url} target="_blank" rel="noreferrer" tabIndex={-1} aria-hidden="true"
                  className={`sheet ${slug(p.domain)}${lit?.has(p.id) ? " lit" : ""}`} onMouseEnter={() => setHover(p)} />
              ))}
            </div>
            <span className="year">{key === "Before 2022" ? "Earlier" : key.endsWith("Q1") ? key.slice(0, 4) : "\u00a0"}</span>
          </div>
        ))}
      </div>
    </figure>
  );
}
