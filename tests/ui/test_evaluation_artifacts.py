"""scripts/check_evaluation_artifacts.py: what the Evaluation page can show from a given checkout."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _script():
    spec = importlib.util.spec_from_file_location("check_evaluation_artifacts",
                                                  ROOT / "scripts/check_evaluation_artifacts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _checkout(tmp_path):
    for rel in ("docs/rag_pipeline_evaluation.md", "eval/baseline_questions.json", "eval/hard_questions.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    return tmp_path


def _pipeline_run(root, name, qfile):
    questions = json.loads((root / qfile).read_text(encoding="utf-8"))["questions"]
    run = root / "eval/results/pipeline_comparison" / name
    run.mkdir(parents=True)
    rows = [{"id": q.get("id", f"q{i}"), "question": q["question"], "pipeline": p,
             "response": {"answer": "A [1].", "citations": [{"marker": 1, "title": "T", "pages": "1"}]},
             "latency_s": 1.0, "trace": {}}
            for i, q in enumerate(questions) for p in ("traditional_rag", "agentic_rag", "verified_agentic_rag")]
    (run / "answers.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (run / "summary.json").write_text(json.dumps({"questions_file": qfile, "n_questions": len(questions),
                                                  "n_errors": 0}), encoding="utf-8")


def test_missing_runs_are_reported(tmp_path):
    rows, _ = _script().check(_checkout(tmp_path))
    status = {name: ok for name, ok, _ in rows}
    assert status["headline table: standard"] and status["headline table: hard"]
    assert not status["per-question answers: standard"] and not status["base vs fine-tuned (PEFT)"]


def test_complete_runs_with_expected_names_are_found(tmp_path):
    root = _checkout(tmp_path)
    _pipeline_run(root, "20261201T000000Z", "eval/baseline_questions.json")
    _pipeline_run(root, "20261202T000000Z", "eval/hard_questions.json")
    rows, _ = _script().check(root)
    status = {name: ok for name, ok, _ in rows}
    assert status["per-question answers: standard"] and status["per-question answers: hard"]


def test_repository_peft_run_is_visible():
    rows, _ = _script().check(ROOT)
    assert dict((n, ok) for n, ok, _ in rows)["base vs fine-tuned (PEFT)"]
