/** Text helpers for citations and evidence. */

const MARKER = /\[(\s*\d+\s*(?:[-–,;]\s*\d+\s*)*)\]/g;

export type Part = { text: string } | { markers: number[]; sentence: string };

function numbers(group: string): number[] {
  return group.split(/[,;]/).flatMap((part) => {
    const [a, b] = part.split(/[-–]/).map((n) => parseInt(n, 10));
    return b !== undefined && b >= a && b - a < 50 ? Array.from({ length: b - a + 1 }, (_, i) => a + i) : [a];
  });
}

/** Split an answer paragraph into text and citation markers. Each marker keeps the sentence it supports. */
export function parseCitations(paragraph: string): Part[] {
  const parts: Part[] = [];
  let at = 0;
  for (const m of paragraph.matchAll(MARKER)) {
    const before = paragraph.slice(at, m.index);
    if (before) parts.push({ text: before });
    const upTo = paragraph.slice(0, m.index).replace(MARKER, "").trimEnd();
    const sentence = upTo.split(/(?<=[.!?])\s+/).at(-1) ?? upTo;
    parts.push({ markers: numbers(m[1]), sentence });
    at = m.index + m[0].length;
  }
  if (at < paragraph.length) parts.push({ text: paragraph.slice(at) });
  return parts;
}

const STOP = new Set("a an the of to in on for and or with by from as at is are was were be that this it its which can may not when how has have more their they such than these into between through also".split(" "));
const words = (t: string) => new Set((t.toLowerCase().match(/[a-z0-9-]{3,}/g) ?? []).filter((w) => !STOP.has(w)));

/** Split a passage and mark the sentence whose wording is closest to the cited claim. */
export function closestSentence(passage: string, claim: string): { text: string; match: boolean }[] {
  const sentences = passage.replace(/\s+/g, " ").trim().split(/(?<=[.!?])\s+(?=[A-Z(])/);
  if (!claim) return sentences.map((text) => ({ text, match: false }));
  const target = words(claim);
  let best = -1;
  let score = 0;
  sentences.forEach((x, i) => {
    const own = words(x);
    const shared = [...own].filter((w) => target.has(w)).length;
    const value = shared < 2 ? 0 : shared / Math.sqrt(own.size || 1);
    if (value > score) { score = value; best = i; }
  });
  return sentences.map((text, i) => ({ text, match: i === best }));
}

/** Words of the rewritten query that were not in the question. */
export function addedWords(question: string, query: string): { text: string; added: boolean }[] {
  const plain = question.trim().replace(/[?!.\s]+$/, "");
  const found = query.toLowerCase().indexOf(plain.toLowerCase());
  if (plain && found >= 0) {
    return [{ text: query.slice(0, found).trim(), added: true }, { text: query.slice(found, found + plain.length), added: false },
      { text: query.slice(found + plain.length).trim(), added: true }].filter((x) => x.text);
  }
  const pool: string[] = question.toLowerCase().match(/[\w-]+/g) ?? [];
  const out: { text: string; added: boolean }[] = [];
  for (const word of query.split(/\s+/)) {
    const i = pool.indexOf(word.toLowerCase().replace(/[^\w-]/g, ""));
    if (i >= 0) pool.splice(i, 1);
    const added = i < 0;
    const last = out.at(-1);
    if (last && last.added === added) last.text += ` ${word}`;
    else out.push({ text: word, added });
  }
  return out;
}

/** Word-level comparison of two drafts (longest common subsequence). */
export function wordDiff(before: string, after: string): { text: string; kind: "same" | "added" | "removed" }[] {
  const a = before.match(/\S+\s*/g) ?? [];
  const b = after.match(/\S+\s*/g) ?? [];
  const key = (w: string) => w.trim();
  const t = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--)
    t[i][j] = key(a[i]) === key(b[j]) ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j], t[i][j + 1]);
  const out: { text: string; kind: "same" | "added" | "removed" }[] = [];
  const push = (text: string, kind: "same" | "added" | "removed") => { const l = out.at(-1); if (l?.kind === kind) l.text += text; else out.push({ text, kind }); };
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && key(a[i]) === key(b[j])) { push(b[j], "same"); i++; j++; }
    else if (i < a.length && (j >= b.length || t[i + 1][j] >= t[i][j + 1])) push(a[i++], "removed");
    else push(b[j++], "added");
  }
  return out;
}
