"""PEFT training data: contract, validation, prompt formatting (Member 2).

Dataset contract (JSONL, one example per line). Member 1 prepares the real dataset in this format:

    {"id": "train-0001",
     "question": "How does Self-RAG decide when to retrieve?",
     "evidence": [                                   # passages in prompt order -> markers [1], [2], ...
        {"chunk_id": "...", "paper_id": "2310.11511v1", "title": "Self-RAG ...",
         "text": "...", "page_start": 4, "page_end": 4},
        ...],
     "answer": "Self-RAG trains the model to emit reflection tokens ... [1][3].",
     "domain": "RAG",                                # optional
     "source": "member1"}                            # optional provenance

Rules
  * ``answer`` cites only markers 1..len(evidence), as ``[n]``.
  * When the evidence does not answer the question, ``answer`` starts with
    ``INSUFFICIENT_EVIDENCE:`` (Member 3's tag), then says what the passages do cover.
    Include such examples (~15-25%) so the adapter learns to abstain.
  * Questions must not come from the evaluation sets (eval/gold_queries.jsonl, eval/hard_queries.jsonl).
  * Already chat-formatted rows ({"messages": [{role, content}, ...]}) are accepted as-is.

Each example is rendered with Member 3's QA prompt (system prompt + numbered passages),
exactly as at inference time, so fine-tuning optimizes the answers the pipeline produces.

CLI
    python -m researchpilot.peft.data validate data/peft/train.jsonl
    python -m researchpilot.peft.data sample --out data/peft/sample.jsonl     # synthetic, pipeline smoke test only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

INSUFFICIENT_TAG = "INSUFFICIENT_EVIDENCE:"
_MARKER = re.compile(r"\[(\s*\d+\s*(?:[-–,;]\s*\d+\s*)*)\]")
_ROLE = {"system": "system", "human": "user", "ai": "assistant", "user": "user", "assistant": "assistant"}


# --------------------------------------------------------------------------- io
def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: invalid JSON ({exc})") from exc
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def dataset_hash(rows: Sequence[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- markers
def markers(answer: str) -> list[int]:
    out: list[int] = []
    for group in _MARKER.findall(answer or ""):
        for part in re.split(r"[,;]", group):
            part = part.strip()
            if re.match(r"^\d+\s*[-–]\s*\d+$", part):
                a, b = (int(x) for x in re.split(r"[-–]", part))
                if 0 < b - a < 50:
                    out.extend(range(a, b + 1))
                    continue
            if part.isdigit():
                out.append(int(part))
    return out


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _jaccard(a: str, b: str) -> float:
    x, y = set(_norm(a).split()), set(_norm(b).split())
    return len(x & y) / len(x | y) if x and y else 0.0


# --------------------------------------------------------------------------- validation
@dataclass
class DataReport:
    n: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        lines = [f"examples: {self.n}", f"stats: {self.stats}"]
        lines += [f"WARNING: {w}" for w in self.warnings[:20]]
        lines += [f"ERROR:   {e}" for e in self.errors[:30]]
        if len(self.errors) > 30:
            lines.append(f"... {len(self.errors) - 30} more errors")
        lines.append("STATUS:  " + ("OK" if self.ok else "FAILED"))
        return "\n".join(lines)


def is_insufficient(answer: str) -> bool:
    return (answer or "").lstrip().startswith(INSUFFICIENT_TAG)


def validate(rows: Sequence[dict[str, Any]], eval_questions: Sequence[str] = (),
             leak_threshold: float = 0.8) -> DataReport:
    rep = DataReport(n=len(rows))
    ids = Counter(str(r.get("id", i)) for i, r in enumerate(rows))
    dupes = [i for i, c in ids.items() if c > 1]
    if dupes:
        rep.errors.append(f"{len(dupes)} duplicate ids, e.g. {dupes[:5]}")
    n_insuff, n_ev, n_chat, cited = 0, [], 0, []
    for i, r in enumerate(rows):
        rid = r.get("id", f"#{i}")
        if "messages" in r:
            n_chat += 1
            roles = [m.get("role") for m in r["messages"]]
            if not roles or roles[-1] != "assistant":
                rep.errors.append(f"{rid}: chat example must end with an assistant message")
            continue
        q, ev, ans = r.get("question"), r.get("evidence"), r.get("answer")
        if not q or not str(q).strip():
            rep.errors.append(f"{rid}: empty question")
        if not isinstance(ev, list):
            rep.errors.append(f"{rid}: 'evidence' must be a list of passages")
            continue
        if not ans or not str(ans).strip():
            rep.errors.append(f"{rid}: empty answer")
            continue
        for j, p in enumerate(ev, 1):
            if not str((p or {}).get("text", "")).strip():
                rep.errors.append(f"{rid}: evidence [{j}] has no text")
        n_ev.append(len(ev))
        used = markers(ans)
        bad = sorted({m for m in used if m < 1 or m > len(ev)})
        if bad:
            rep.errors.append(f"{rid}: answer cites {bad} but only {len(ev)} passages are given")
        if is_insufficient(ans):
            n_insuff += 1
        elif not used:
            rep.warnings.append(f"{rid}: answer has no [n] citations")
        cited.append(len(set(used)))
        if eval_questions:
            best = max(eval_questions, key=lambda e: _jaccard(q, e))
            score = _jaccard(q, best)
            if score >= leak_threshold:
                rep.errors.append(f"{rid}: question overlaps an evaluation question "
                                  f"({score:.2f}): {best[:80]!r}")
    m = rep.n - n_chat
    rep.stats = {"chat_format": n_chat, "structured": m,
                 "insufficient_share": round(n_insuff / m, 3) if m else None,
                 "mean_passages": round(sum(n_ev) / len(n_ev), 2) if n_ev else None,
                 "mean_distinct_citations": round(sum(cited) / len(cited), 2) if cited else None}
    if m and not n_insuff:
        rep.warnings.append("no INSUFFICIENT_EVIDENCE examples: the adapter will not learn to abstain")
    return rep


def load_eval_questions(paths: Sequence[str | Path]) -> list[str]:
    out: list[str] = []
    for p in paths:
        p = Path(p)
        if p.exists():
            out += [r["query"] for r in load_jsonl(p) if r.get("query")]
    return out


# --------------------------------------------------------------------------- prompt formatting
def to_messages(example: dict[str, Any]) -> list[dict[str, str]]:
    """Render an example with Member 3's QA prompt (identical to inference) + the target answer."""
    if "messages" in example:
        return [{"role": _ROLE.get(m["role"], m["role"]), "content": m["content"]} for m in example["messages"]]
    from researchpilot.intelligence.citations import to_evidence
    from researchpilot.intelligence.prompts import QA_PROMPT, format_context

    evidence = to_evidence(example["evidence"])
    prompt = QA_PROMPT.format_messages(question=example["question"], context=format_context(evidence))
    msgs = [{"role": _ROLE.get(m.type, m.type), "content": m.content} for m in prompt]
    return msgs + [{"role": "assistant", "content": example["answer"].strip()}]


def prompt_messages(question: str, passages: Sequence[Any]) -> list[dict[str, str]]:
    """Inference-time messages (no answer) for an adapter smoke test."""
    return to_messages({"question": question, "evidence": list(passages), "answer": "x"})[:-1]


def split(rows: Sequence[dict[str, Any]], eval_ratio: float = 0.1, seed: int = 42):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n_eval = int(round(len(rows) * eval_ratio)) if len(rows) >= 10 else 0
    return rows[n_eval:], rows[:n_eval]


# --------------------------------------------------------------------------- synthetic sample
_SENT = re.compile(r"(?<=[.!?])\s+")


def make_sample(chunks: Sequence[Any], n_papers: int = 40, seed: int = 7, insufficient_share: float = 0.2) -> list[dict]:
    """SYNTHETIC examples to smoke-test the training pipeline end to end.

    Questions are built from paper titles (never from the evaluation sets), answers are
    extractive with correct [n] citations. NOT a training set for the final adapter:
    Member 1's dataset replaces it.
    """
    rng = random.Random(seed)
    by_paper: dict[str, list[Any]] = defaultdict(list)
    for c in chunks:
        if len(c.text) > 300:
            by_paper[c.paper_id].append(c)
    papers = [p for p, cs in by_paper.items() if len(cs) >= 3]
    rng.shuffle(papers)
    rows = []
    as_passage = lambda c: {"chunk_id": c.chunk_id, "paper_id": c.paper_id, "title": c.title, "text": c.text,  # noqa: E731
                            "page_start": c.page_start, "page_end": c.page_end, "domain": c.domain}
    for i, pid in enumerate(papers[:n_papers]):
        own = rng.sample(by_paper[pid], 3)
        others = [rng.choice(by_paper[o]) for o in rng.sample([p for p in papers if p != pid], 2)]
        title = own[0].title
        question = f"What problem does the paper '{title}' address and what approach does it take?"
        if rng.random() < insufficient_share:
            evidence = others + [rng.choice(by_paper[rng.choice([p for p in papers if p != pid])])]
            topics = "; ".join(f"{e['title'][:60]} [{k}]" for k, e in enumerate(map(as_passage, evidence), 1))
            answer = f"{INSUFFICIENT_TAG} The passages do not discuss this paper. They cover: {topics}."
            rows.append({"id": f"synthetic-{i:04d}", "question": question, "evidence": [as_passage(c) for c in evidence],
                         "answer": answer, "domain": own[0].domain, "source": "synthetic_smoke"})
            continue
        evidence = own + others
        order = list(range(len(evidence)))
        rng.shuffle(order)
        evidence = [evidence[k] for k in order]
        parts = []
        for marker, c in enumerate(evidence, 1):
            if c.paper_id == pid:
                sents = [s for s in _SENT.split(" ".join(c.text.split())) if 40 <= len(s) <= 300]
                if sents:
                    parts.append(f"{sents[0].rstrip('.')} [{marker}].")
        rows.append({"id": f"synthetic-{i:04d}", "question": question, "evidence": [as_passage(c) for c in evidence],
                     "answer": " ".join(parts) or f"{INSUFFICIENT_TAG} The passages are too fragmentary [1].",
                     "domain": own[0].domain, "source": "synthetic_smoke"})
    return rows


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m researchpilot.peft.data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check a training file against the dataset contract")
    v.add_argument("path")
    v.add_argument("--eval-sets", nargs="*", default=["eval/gold_queries.jsonl", "eval/hard_queries.jsonl"])
    s = sub.add_parser("sample", help="write a synthetic smoke-test dataset from the corpus")
    s.add_argument("--out", default="data/peft/sample.jsonl")
    s.add_argument("--n", type=int, default=40)
    args = ap.parse_args(argv)

    if args.cmd == "validate":
        rows = load_jsonl(args.path)
        rep = validate(rows, load_eval_questions(args.eval_sets))
        print(rep.summary())
        return 0 if rep.ok else 1

    from researchpilot.retrieval.config import RetrievalConfig
    from researchpilot.retrieval.loader import load_chunks

    chunks, _ = load_chunks(RetrievalConfig.from_env(strict=False), raise_on_error=False)
    rows = make_sample(chunks, n_papers=args.n)
    print(f"wrote {len(rows)} synthetic examples -> {write_jsonl(rows, args.out)}")
    print(validate(rows).summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
