"""Complete Member 2 evaluation in one command, verify it, and write one summary.

    python scripts/run_full_evaluation.py                  # retrieval + generation (Qwen), ~30-60 min on a GPU
    python scripts/run_full_evaluation.py --skip-llm       # retrieval only (~3 min)
    python scripts/run_full_evaluation.py --verify-only    # re-check the last run's outputs

Steps
  1. Retrieval report with the configured loop (single-shot vs Member 1 transform vs rule-based)
     on the gold, hard and smoke sets            -> eval/results/RETRIEVAL_REPORT.md
  2. Same report with retry_on_partial=true      -> eval/results/retry_on_partial/RETRIEVAL_REPORT.md
  3. Generation, traditional vs agentic, on the SAME question file for both
     (baseline questions and hard questions)      -> eval/results/{baseline_rag,agentic_rag}/<run_id>/
     plus an agentic run with retry_on_partial on the hard questions if step 2 showed it helps.
  4. Verification (same question set and ids on both sides, no errors, reports complete).
  5. eval/results/EVALUATION_SUMMARY.md + evaluation_manifest.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

RESULTS = ROOT / "eval" / "results"
QUESTION_SETS = {"baseline": ROOT / "eval" / "baseline_questions.json", "hard": ROOT / "eval" / "hard_questions.json"}
GEN_KEYS = ("grounded_rate", "insufficient_evidence_rate", "mean_citations", "mean_distinct_papers_cited",
            "invalid_citation_markers", "mean_latency_s")
RET_KEYS = ("recall@5", "precision@5", "mrr", "hit@5")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _rel(p: Path) -> str:
    """Repo-relative when possible (portable manifest), absolute otherwise."""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _abs(s: str) -> Path:
    p = Path(s)
    return p if p.is_absolute() else ROOT / p


def _fmt(v: Any) -> str:
    return f"{v:.3f}" if isinstance(v, float) else ("—" if v is None else str(v))


# --------------------------------------------------------------------------- steps
def retrieval_reports(cfg, retriever, results: Path, gold_path: Path | None = None,
                      hard_path: Path | None = None) -> dict[str, Any]:
    from researchpilot.retrieval.report import build_report

    out = {}
    for label, rop in (("configured", cfg.retry_on_partial), ("retry_on_partial", True)):
        c = copy.deepcopy(cfg)
        c.retry_on_partial = rop
        target = results if label == "configured" else results / "retry_on_partial"
        print(f"[retrieval] report: {label} (retry_on_partial={rop}) -> {target}")
        out[label] = build_report(c, out_dir=target, retriever=retriever,
                                  gold_path=gold_path or ROOT / "eval" / "gold_queries.jsonl",
                                  hard_path=hard_path or ROOT / "eval" / "hard_queries.jsonl")
    return out


def retry_on_partial_helps(reports: dict[str, Any]) -> tuple[bool, str]:
    """Better Recall@5 or MRR on hard, and no worse on gold."""
    try:
        base, rop = reports["configured"]["effectiveness"], reports["retry_on_partial"]["effectiveness"]
        loop = next(k for k in base["gold"]["methods"] if k.startswith("agentic loop"))
        bh, rh = base["hard"]["methods"][loop], rop["hard"]["methods"][loop]
        bg, rg = base["gold"]["methods"][loop], rop["gold"]["methods"][loop]
    except (KeyError, StopIteration):
        return False, "not enough data (needs labelled gold and hard sets)"
    gain = (rh["recall@5"] - bh["recall@5"], rh["mrr"] - bh["mrr"])
    loss = (rg["recall@5"] - bg["recall@5"], rg["mrr"] - bg["mrr"])
    helps = (gain[0] > 0.005 or gain[1] > 0.005) and min(loss) >= -0.005
    why = (f"hard Recall@5 {bh['recall@5']:.3f}->{rh['recall@5']:.3f}, MRR {bh['mrr']:.3f}->{rh['mrr']:.3f}; "
           f"gold Recall@5 {bg['recall@5']:.3f}->{rg['recall@5']:.3f}, MRR {bg['mrr']:.3f}->{rg['mrr']:.3f}")
    return helps, why


def generation_runs(cfg, retriever, llm, stamp: str, results: Path, sets: dict[str, Path], limit: int | None,
                    extra_rop: bool) -> list[dict[str, Any]]:
    import run_agentic
    import run_baseline

    runs = []
    for name, qfile in sets.items():
        questions = run_baseline.load_questions(qfile)[:limit]
        top_k = cfg.default_top_k
        variants = [("agentic", cfg)]
        if extra_rop and name == "hard":
            rop = copy.deepcopy(cfg)
            rop.retry_on_partial = True
            variants.append(("agentic_retry_on_partial", rop))
        print(f"[generation] {name}: traditional RAG ({len(questions)} questions)")
        b_dir, b_sum = run_baseline.run(questions, retriever, llm, top_k, results / "baseline_rag",
                                        f"{stamp}_{name}", echo=False)
        for label, c in variants:
            print(f"[generation] {name}: {label}")
            a_dir, a_sum = run_agentic.run(questions, retriever, llm, top_k, results / "agentic_rag", c,
                                           f"{stamp}_{name}_{label}", echo=False)
            (a_dir / "comparison.md").write_text(run_agentic.compare(a_dir, b_dir), encoding="utf-8")
            runs.append({"set": name, "variant": label, "questions_file": _rel(qfile),
                         "questions_sha": _sha(qfile), "n": len(questions), "baseline_dir": _rel(b_dir),
                         "agentic_dir": _rel(a_dir), "baseline": b_sum, "agentic": a_sum})
    return runs


# --------------------------------------------------------------------------- verification
def _ids(run_dir: Path) -> list[str]:
    path = run_dir / "answers.jsonl"
    return [json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def verify(manifest: dict[str, Any], results: Path = RESULTS) -> list[tuple[bool, str]]:
    checks: list[tuple[bool, str]] = []
    rep_path = results / "report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        eff = rep.get("effectiveness", {})
        checks.append((rep.get("primary_eval_set") == "gold", "retrieval report headline uses the labelled gold set"))
        checks.append(("hard" in eff, "retrieval report includes the hard set"))
        checks.append((all(len(e.get("methods", {})) >= 2 for e in eff.values()),
                       "every eval set compares single-shot with the agentic loop"))
    else:
        checks.append((False, "eval/results/report.json exists"))
    checks.append(((results / "retry_on_partial" / "RETRIEVAL_REPORT.md").exists(), "retry_on_partial report exists"))
    for run in manifest.get("generation", []):
        tag = f"{run['set']}/{run['variant']}"
        b, a = _abs(run["baseline_dir"]), _abs(run["agentic_dir"])
        bi, ai = _ids(b), _ids(a)
        checks.append((bool(bi) and sorted(bi) == sorted(ai), f"{tag}: traditional and agentic answered the same question ids ({len(bi)})"))
        checks.append((len(bi) == run["n"], f"{tag}: all {run['n']} questions answered"))
        checks.append((run["baseline"]["n_errors"] == 0 and run["agentic"]["n_errors"] == 0, f"{tag}: no errors"))
        qf = _abs(run["questions_file"])
        checks.append((qf.exists() and _sha(qf) == run["questions_sha"], f"{tag}: question file unchanged since the run"))
        cmp_path = a / "comparison.md"
        rows = sum(1 for l in cmp_path.read_text(encoding="utf-8").splitlines() if l.startswith("| ") and
                   not l.startswith(("| id", "| Metric", "|---"))) if cmp_path.exists() else 0
        checks.append((cmp_path.exists() and rows >= len(bi), f"{tag}: comparison.md has a row for every question"))
    return checks


# --------------------------------------------------------------------------- summary
def summary_markdown(manifest: dict[str, Any], reports: dict[str, Any] | None, checks: list[tuple[bool, str]]) -> str:
    L = ["# ResearchPilot — Member 2 evaluation summary", "",
         f"_Run {manifest['stamp']} · embedding `{manifest['config'].get('embedding_model')}` · "
         f"LLM `{manifest.get('llm') or 'not run'}` · query transformer `{manifest['config'].get('query_transformer')}`_", ""]
    if reports:
        L += ["## Retrieval", "", "| Set | Method | retry_on_partial | Recall@5 | Precision@5 | MRR | Hit@5 |",
              "|---|---|---|---|---|---|---|"]
        for label, rep in reports.items():
            for set_name in ("gold", "hard"):
                for method, m in rep["effectiveness"].get(set_name, {}).get("methods", {}).items():
                    if label == "retry_on_partial" and method == "single-shot":
                        continue
                    rop = rep["config"].get("retry_on_partial")
                    L.append(f"| {set_name} | {method} | {rop} | " + " | ".join(_fmt(m.get(k)) for k in RET_KEYS) + " |")
        helps, why = manifest["retry_on_partial"]
        verdict = ('helps, so set `"retry_on_partial": true` in configs/retrieval.json' if helps
                   else "no measurable gain; keep false")
        L += ["", f"**retry_on_partial:** {verdict} ({why}).", ""]
        hb = reports["configured"].get("hard_set_behaviour")
        if hb:
            L += [f"Configured loop on the hard set: accepted first time {hb['accepted_first_attempt_rate']:.0%}, "
                  f"mean retries {hb['mean_retries']}, evidence {hb['evidence_status']}.", ""]
    if manifest.get("generation"):
        L += ["## Generation (traditional vs agentic, same questions)", "",
              "| Questions | Pipeline | n | Grounded | Abstained | Citations | Papers cited | Invalid markers | Latency s | Mean retries |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        shown = set()
        for run in manifest["generation"]:
            if (run["set"], "traditional") not in shown:
                shown.add((run["set"], "traditional"))
                b = run["baseline"]
                L.append(f"| {run['set']} | traditional | {b['n_answered']} | " +
                         " | ".join(_fmt(b.get(k)) for k in GEN_KEYS) + " | — |")
            a = run["agentic"]
            L.append(f"| {run['set']} | {run['variant']} | {a['n_answered']} | " +
                     " | ".join(_fmt(a.get(k)) for k in GEN_KEYS) + f" | {_fmt(a.get('mean_retries'))} |")
        L += ["", "Per-question tables: `comparison.md` in each `eval/results/agentic_rag/<run>/` folder.", ""]
    L += ["## Verification", ""] + [f"- [{'x' if ok else ' '}] {msg}" for ok, msg in checks]
    L += ["", f"**{'ALL CHECKS PASSED' if all(ok for ok, _ in checks) else 'SOME CHECKS FAILED: see unticked items'}**", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- main
def run_all(cfg=None, retriever=None, llm=None, *, skip_llm: bool = False, limit: int | None = None,
            provider: str | None = None, model: str | None = None, results: Path = RESULTS,
            question_sets: dict[str, Path] | None = None, gold_path: Path | None = None,
            hard_path: Path | None = None) -> tuple[dict[str, Any], list[tuple[bool, str]]]:
    from researchpilot.retrieval import RetrievalConfig, get_retriever

    t0 = time.perf_counter()
    cfg = cfg or RetrievalConfig.from_env()
    retriever = retriever or get_retriever(cfg)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results.mkdir(parents=True, exist_ok=True)
    reports = retrieval_reports(cfg, retriever, results, gold_path, hard_path)
    manifest: dict[str, Any] = {"stamp": stamp, "config": cfg.to_dict(),
                                "retry_on_partial": retry_on_partial_helps(reports), "generation": []}
    if not skip_llm:
        from researchpilot.intelligence.model_factory import build_chat_model, model_name

        llm = llm or build_chat_model(provider, model)
        manifest["llm"] = model_name(llm)
        sets = {k: v for k, v in (question_sets or QUESTION_SETS).items() if v.exists()}
        manifest["generation"] = generation_runs(cfg, retriever, llm, stamp, results, sets, limit,
                                                 extra_rop=manifest["retry_on_partial"][0])
    checks = verify(manifest, results)
    manifest["checks"] = [{"ok": ok, "check": msg} for ok, msg in checks]
    manifest["minutes"] = round((time.perf_counter() - t0) / 60, 1)
    (results / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    (results / "EVALUATION_SUMMARY.md").write_text(summary_markdown(manifest, reports, checks), encoding="utf-8")
    return manifest, checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run, verify and summarise the Member 2 evaluation.")
    ap.add_argument("--skip-llm", action="store_true", help="retrieval reports only (no Qwen runs)")
    ap.add_argument("--verify-only", action="store_true", help="re-check the outputs of the last run")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions of each set (quick test)")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.verify_only:
        manifest = json.loads((RESULTS / "evaluation_manifest.json").read_text(encoding="utf-8"))
        checks = verify(manifest)
    else:
        manifest, checks = run_all(skip_llm=args.skip_llm, limit=args.limit, provider=args.provider, model=args.model)
        print((RESULTS / "EVALUATION_SUMMARY.md").read_text(encoding="utf-8"))
    for ok, msg in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {msg}")
    return 0 if all(ok for ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
