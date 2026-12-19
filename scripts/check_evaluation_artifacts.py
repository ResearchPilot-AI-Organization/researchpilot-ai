"""What will the Evaluation page show on a fresh clone? Checks the files it reads, with the names it expects.

    python scripts/check_evaluation_artifacts.py            # report
    python scripts/check_evaluation_artifacts.py --strict   # exit 1 if anything is missing (final check)
    python scripts/check_evaluation_artifacts.py --tracked  # judge only files committed to git (= a fresh clone)

The page reads (src/researchpilot/ui/evaluation.py):
  * headline tables      docs/rag_pipeline_evaluation.md, sections 5-7 (standard) and 15 (hard)
  * per-question answers eval/results/pipeline_comparison/<run>/{summary.json, answers.jsonl[, quality_scores.jsonl]}
                         one complete, error-free run per question set (12 standard, 29 hard questions)
  * base vs fine-tuned   eval/results/peft_comparison/<run>/{summary.json, answers.jsonl}
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchpilot.ui.evaluation import PIPELINES, SETS, load_evaluation, load_questions  # noqa: E402

NEEDED_METRICS = ("citation_coverage", "latency_s", "faithfulness")


def tracked_copy(root: Path) -> Path:
    """A temporary folder holding only the files git tracks: what a fresh clone contains."""
    files = subprocess.run(["git", "ls-files", "docs", "eval"], cwd=root, capture_output=True, text=True,
                           check=True).stdout.splitlines()
    tmp = Path(tempfile.mkdtemp(prefix="rp-clone-"))
    for f in files:
        (tmp / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / f, tmp / f)
    return tmp


def check(root: Path) -> tuple[list[tuple[str, bool, str]], dict]:
    ev = load_evaluation(root)
    rows: list[tuple[str, bool, str]] = []
    for name in ("standard", "external", "hard"):
        metrics = ev["sets"].get(name, {})
        have = [m for m in NEEDED_METRICS if m in metrics] if name != "external" else list(metrics)
        ok = bool(metrics) and (name == "external" or len(have) == len(NEEDED_METRICS))
        rows.append((f"headline table: {name}", ok,
                     f"{len(metrics)} metrics from docs/rag_pipeline_evaluation.md" if ok
                     else "missing or unparsable section in docs/rag_pipeline_evaluation.md"))
    for name, qfile in SETS.items():
        expected = len((json.loads((root / qfile).read_text(encoding="utf-8")) or {}).get("questions", [])) \
            if (root / qfile).exists() else 0
        data = load_questions(root, name)
        run, questions = data["run"], data["questions"]
        if run is None:
            rows.append((f"per-question answers: {name}", False,
                         f"no complete run of {qfile} ({expected} questions, 0 errors) in "
                         "eval/results/pipeline_comparison/"))
            continue
        complete = [q for q in questions if set(q["results"]) == set(PIPELINES.values())]
        scored = sum(1 for q in questions for r in q["results"].values() if r.get("scores"))
        ok = len(complete) == expected
        rows.append((f"per-question answers: {name}", ok,
                     f"run {run}: {len(complete)}/{expected} questions with all 3 pipelines"
                     + ("" if scored else "; no quality_scores.jsonl (scores column empty)")))
    peft = ev["peft"]
    rows.append(("base vs fine-tuned (PEFT)", bool(peft),
                 f"run {peft['run']}: {peft['questions']} questions" if peft
                 else "no complete run in eval/results/peft_comparison/"))
    return rows, ev


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--tracked", action="store_true", help="only files committed to git (what a clone gets)")
    args = ap.parse_args(argv)
    root = tracked_copy(ROOT) if args.tracked else ROOT
    try:
        rows, _ = check(root)
    finally:
        if args.tracked:
            shutil.rmtree(root, ignore_errors=True)
    print(f"Evaluation page, {'committed files only (fresh clone)' if args.tracked else 'this working copy'}:")
    for name, ok, detail in rows:
        print(f"  [{'OK' if ok else 'MISSING'}] {name}: {detail}")
    missing = [r for r in rows if not r[1]]
    if missing:
        print("\nTo show per-question answers after a clone, commit the run folders that "
              "scripts/compare_rag_pipelines.py wrote (one per question set), e.g.\n"
              "  git add eval/results/pipeline_comparison/<standard run> eval/results/pipeline_comparison/<hard run>")
    return 1 if (args.strict and missing) else 0


if __name__ == "__main__":
    sys.exit(main())
