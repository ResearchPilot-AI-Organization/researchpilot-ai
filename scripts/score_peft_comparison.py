"""Score a base-vs-adapter run from scripts/compare_peft.py.

compare_peft.py writes the answers (answers.jsonl) but only run info in summary.json. This computes the
metrics, with the same definitions as run_baseline.py, and writes them next to the run:

    python scripts/score_peft_comparison.py                       # newest run in eval/results/peft_comparison
    python scripts/score_peft_comparison.py eval/results/peft_comparison/<run>

Writes <run>/metrics.json and <run>/comparison.md, and prints the table.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "eval/results/peft_comparison"
LABELS = {"base_qwen": "Base Qwen2.5-3B", "peft_qwen": "+ QLoRA adapter"}
ROWS = [  # (key, label, higher is better?)
    ("grounded_rate", "Grounded answers (valid citation, not abstained)", True),
    ("insufficient_evidence_rate", "Abstained (INSUFFICIENT_EVIDENCE)", None),
    ("mean_citations", "Citations per answer", True),
    ("mean_distinct_papers_cited", "Distinct papers cited per answer", True),
    ("invalid_citation_markers", "Invalid citation markers (total)", False),
    ("uncited_answers", "Answers with no citation and no abstention", False),
    ("mean_answer_words", "Answer length (words)", None),
    ("mean_latency_s", "Latency per answer (s)", False),
    ("n_errors", "Errors", False),
]


def _mean(values: Sequence[float], digits: int = 3) -> float | None:
    return round(statistics.mean(values), digits) if values else None


def load_records(run: Path) -> list[dict[str, Any]]:
    path = run / "answers.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def score(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("response") and not r.get("error")]
    resp = [r["response"] for r in ok]
    abstained = [bool(x.get("insufficient_evidence")) for x in resp]
    return {
        "n_questions": len(rows),
        "n_answered": len(ok),
        "n_errors": len(rows) - len(ok),
        "grounded_rate": _mean([float(bool(x.get("citations")) and not a) for x, a in zip(resp, abstained)]),
        "insufficient_evidence_rate": _mean([float(a) for a in abstained]),
        "mean_citations": _mean([len(x.get("citations", [])) for x in resp], 2),
        "mean_distinct_papers_cited": _mean([len({c["paper_id"] for c in x.get("citations", [])}) for x in resp], 2),
        "invalid_citation_markers": sum(len(x.get("invalid_citation_markers", [])) for x in resp),
        "uncited_answers": sum(1 for x, a in zip(resp, abstained) if not x.get("citations") and not a),
        "mean_answer_words": _mean([len(str(x.get("answer", "")).split()) for x in resp], 1),
        "mean_latency_s": _mean([r["latency_s"] for r in ok if r.get("latency_s") is not None], 2),
    }


def _fmt(v: Any, key: str) -> str:
    if v is None:
        return "–"
    if key.endswith("_rate"):
        return f"{v:.0%}"
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def compare(records: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(r["pipeline"], []).append(r)
    missing = {"base_qwen", "peft_qwen"} - groups.keys()
    if missing:
        raise SystemExit(f"answers.jsonl has no records for: {', '.join(sorted(missing))}")
    metrics = {k: score(groups[k]) for k in ("base_qwen", "peft_qwen")}
    b, p = metrics["base_qwen"], metrics["peft_qwen"]

    lines = ["| Metric | Base Qwen2.5-3B | + QLoRA adapter | Change |", "|---|---|---|---|"]
    for key, label, better in ROWS:
        x, y = b.get(key), p.get(key)
        change = ""
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and x != y:
            diff = y - x
            change = f"{diff * 100:+.0f} pp" if key.endswith("_rate") else f"{round(diff, 3):+g}"
            if better is not None:
                change += " ✓" if (diff > 0) == better else " ✗"
        lines.append(f"| {label} | {_fmt(x, key)} | {_fmt(y, key)} | {change} |")

    by_id: dict[str, dict[str, Any]] = {}
    for name in ("base_qwen", "peft_qwen"):
        for r in groups[name]:
            by_id.setdefault(r["id"], {"question": r["question"]})[name] = r.get("response") or {}

    def cell(x: dict) -> str:
        if not x:
            return "error"
        if x.get("insufficient_evidence"):
            return "abstained"
        n = len(x.get("citations", []))
        bad = len(x.get("invalid_citation_markers", []))
        return f"{n} cit." + (f", {bad} invalid" if bad else "")

    flips = {"newly_abstains": [], "stops_abstaining": []}
    lines += ["", "| id | question | base | adapter |", "|---|---|---|---|"]
    for qid, d in by_id.items():
        base, tuned = d.get("base_qwen", {}), d.get("peft_qwen", {})
        lines.append(f"| {qid} | {d['question'][:70]} | {cell(base)} | {cell(tuned)} |")
        if base and tuned and bool(base.get("insufficient_evidence")) != bool(tuned.get("insufficient_evidence")):
            flips["newly_abstains" if tuned.get("insufficient_evidence") else "stops_abstaining"].append(qid)
    metrics["abstention_changes"] = flips
    return metrics, "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", nargs="?", type=Path, help="run folder (default: newest in eval/results/peft_comparison)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    run = args.run
    if run is None:
        runs = sorted(p.parent for p in RUNS.glob("*/answers.jsonl"))
        if not runs:
            raise SystemExit(f"no runs in {RUNS}")
        run = runs[-1]
    metrics, table = compare(load_records(run))
    info = json.loads((run / "summary.json").read_text(encoding="utf-8")) if (run / "summary.json").exists() else {}
    flips = metrics["abstention_changes"]
    notes = []
    if flips["newly_abstains"]:
        notes.append(f"The adapter abstains on {len(flips['newly_abstains'])} question(s) the base model answered: "
                     f"{', '.join(flips['newly_abstains'])}.")
    if flips["stops_abstaining"]:
        notes.append(f"The adapter answers {len(flips['stops_abstaining'])} question(s) the base model abstained on: "
                     f"{', '.join(flips['stops_abstaining'])}.")
    md = "\n".join([
        f"# PEFT comparison: run {run.name}", "",
        f"Base model `{info.get('base_model', 'Qwen/Qwen2.5-3B-Instruct')}`, adapter `{info.get('adapter', '?')}`, "
        f"{metrics['base_qwen']['n_questions']} questions from `{info.get('questions_file', '?')}`. "
        "Both models get exactly the same evidence for each question (traditional RAG prompt), so differences come "
        "from the adapter alone.", "",
        table, "", *notes,
    ]) + "\n"
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (run / "comparison.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {run / 'metrics.json'} and {run / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
