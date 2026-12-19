"""scripts/score_peft_comparison.py on a synthetic compare_peft.py run."""

import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "score_peft_comparison.py"


def _load():
    spec = importlib.util.spec_from_file_location("score_peft_comparison", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resp(n_cit, abstain=False, invalid=()):
    return {"query": "q", "answer": "a b c", "evidence": [], "insufficient_evidence": abstain,
            "invalid_citation_markers": list(invalid),
            "citations": [{"marker": i, "paper_id": f"P{i}"} for i in range(1, n_cit + 1)]}


def test_scores_and_writes_comparison(tmp_path):
    rows = []
    for name in ("base_qwen", "peft_qwen"):
        for i in range(1, 5):
            abstain = name == "peft_qwen" and i == 2
            rows.append({"id": f"q{i}", "question": f"Q{i}?", "pipeline": name, "latency_s": 2.0,
                         "response": _resp(0 if abstain else 2, abstain, (9,) if name == "base_qwen" and i == 4 else ()),
                         "error": None})
    rows.append({"id": "q5", "question": "Q5?", "pipeline": "peft_qwen", "response": None, "error": "OOM"})
    (tmp_path / "answers.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert _load().main([str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["base_qwen"]["grounded_rate"] == 1.0 and m["peft_qwen"]["grounded_rate"] == 0.75
    assert m["peft_qwen"]["insufficient_evidence_rate"] == 0.25 and m["peft_qwen"]["n_errors"] == 1
    assert m["base_qwen"]["invalid_citation_markers"] == 1
    assert m["abstention_changes"]["newly_abstains"] == ["q2"]
    md = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert "| Grounded answers (valid citation, not abstained) | 100% | 75% | -25 pp ✗ |" in md
