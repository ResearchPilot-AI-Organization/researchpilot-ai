"""Evaluation data for the interface, read from the project's own files.

* Headline numbers are parsed from ``docs/rag_pipeline_evaluation.md``, so the interface and the
  report cannot disagree.
* Question-by-question answers come from the saved runs in ``eval/results/pipeline_comparison``
  (one complete run per question set, committed so a fresh clone shows them); without them only the
  headline numbers are shown. ``scripts/check_evaluation_artifacts.py`` reports what is missing.
* Base versus fine-tuned results appear once ``scripts/compare_peft.py`` has produced a run.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

PIPELINES = {"traditional_rag": "traditional", "agentic_rag": "agentic", "verified_agentic_rag": "verified"}
SETS = {"standard": "eval/baseline_questions.json", "hard": "eval/hard_questions.json"}
SECTIONS = {"standard": (5, 6), "external": (7,), "hard": (15,)}
METRICS = {
    "questions evaluated": "questions", "questions processed": "questions", "questions answered": "answered",
    "citation coverage": "citation_coverage", "invalid citation markers": "invalid_markers",
    "mean latency": "latency_s", "automated answer revisions": "revisions", "answer revisions": "revisions",
    "abstained answers": "abstained", "abstentions": "abstained", "execution errors": "errors",
    "faithfulness": "faithfulness", "citation correctness": "citation_correctness",
    "completeness": "completeness", "relevance": "relevance",
}


def parse_report(text: str) -> dict[str, dict[str, list[float]]]:
    """``{"standard": {"latency_s": [traditional, agentic, verified], ...}, ...}``"""
    parts = re.split(r"^## (\d+)\.", text, flags=re.M)
    sections = {int(n): body for n, body in zip(parts[1::2], parts[2::2])}
    out: dict[str, dict[str, list[float]]] = {}
    for name, numbers in SECTIONS.items():
        rows: dict[str, list[float]] = {}
        for line in "\n".join(sections.get(n, "") for n in numbers).splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            key = METRICS.get(re.sub(r"\s*\(.*?\)", "", cells[0]).lower())
            if key and len(cells) == 4:
                try:
                    rows[key] = [float(c) for c in cells[1:]]
                except ValueError:
                    continue
        out[name] = rows
    return out


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


def find_run(root: Path, name: str) -> Path | None:
    """Newest complete, error-free comparison run for a question set."""
    questions = _json(root / SETS[name]) or {}
    expected = len(questions.get("questions", []))
    folders = sorted((root / "eval/results/pipeline_comparison").glob("*/summary.json"), reverse=True)
    for path in folders:
        info = _json(path) or {}
        if (Path(str(info.get("questions_file", ""))).name == Path(SETS[name]).name
                and info.get("n_questions") == expected and not info.get("n_errors")):
            return path.parent
    return None


def load_questions(root: Path, name: str) -> dict[str, Any]:
    run = find_run(root, name)
    if run is None:
        return {"run": None, "questions": []}
    scores = {(r["id"], r["pipeline"]): r.get("scores") for r in _jsonl(run / "quality_scores.jsonl")}
    grouped: dict[str, dict[str, Any]] = {}
    for rec in _jsonl(run / "answers.jsonl"):
        pipeline, response = PIPELINES.get(rec["pipeline"]), rec.get("response")
        if not pipeline or not response:
            continue
        item = grouped.setdefault(rec["id"], {"id": rec["id"], "question": rec["question"],
                                              "domain": rec.get("domain"), "results": {}})
        trace = rec.get("trace") or {}
        retrieval = trace.get("retrieval_trace") or trace
        item["results"][pipeline] = {
            "answer": response["answer"], "latency_s": rec.get("latency_s"),
            "citations": [{"marker": c["marker"], "title": c["title"], "pages": c.get("pages", "")}
                          for c in response.get("citations", [])],
            "abstained": bool(response.get("insufficient_evidence")
                              or response.get("stop_reason") in ("verification_failed", "insufficient_retrieval")),
            "revisions": trace.get("revision_count", 0), "retries": retrieval.get("retries", 0),
            "scores": scores.get((rec["id"], rec["pipeline"])),
        }
    return {"run": run.name, "questions": list(grouped.values())}


def load_peft(root: Path) -> dict[str, Any] | None:
    """Base versus fine-tuned model, from the newest complete run."""
    for path in sorted((root / "eval/results/peft_comparison").glob("*/summary.json"), reverse=True):
        info = _json(path) or {}
        if info.get("n_errors"):
            continue
        groups: dict[str, list[dict[str, Any]]] = {}
        for rec in _jsonl(path.parent / "answers.jsonl"):
            groups.setdefault(rec["pipeline"], []).append(rec)
        if not {"base_qwen", "peft_qwen"} <= groups.keys():
            continue
        result: dict[str, Any] = {"run": path.parent.name, "questions": info.get("n_questions")}
        for key, rows in groups.items():
            answered = [r for r in rows if r.get("response") and not r["response"].get("insufficient_evidence")]
            result[key] = {
                "answered": len(answered), "latency_s": round(mean(r["latency_s"] for r in rows), 3),
                "citation_coverage": round(100 * mean(bool(r["response"]["citations"]) for r in answered), 2)
                if answered else None,
            }
        return result
    return None


def load_evaluation(root: Path) -> dict[str, Any]:
    report = root / "docs/rag_pipeline_evaluation.md"
    text = report.read_text(encoding="utf-8") if report.is_file() else ""
    runs = {name: run.name if (run := find_run(root, name)) else None for name in SETS}
    return {"sets": parse_report(text), "runs": runs, "peft": load_peft(root)}
