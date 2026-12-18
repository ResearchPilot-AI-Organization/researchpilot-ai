"""PEFT split, validation, handover manifest and train --val (Member 2)."""

import json

from researchpilot.peft.data import (
    INSUFFICIENT_TAG, check_split, split_grouped, verify_handover, write_handover,
)


# ------------------------------------------------------------------ split + handover
def _rows(n_papers=20, per=3):
    rows = []
    for p in range(n_papers):
        for i in range(per):
            ans = f"{INSUFFICIENT_TAG} not covered [1]." if i == 2 else f"Answer about topic {p} item {i} [1]."
            rows.append({"id": f"r{p}-{i}", "question": f"What is distinctive topic{p} question variant{i} about?",
                         "evidence": [{"paper_id": f"P{p}", "title": "T", "text": "x"}], "answer": ans,
                         "domain": ["LLM", "RAG", "Agentic AI"][p % 3], "seed_paper_id": f"P{p}"})
    return rows


def test_split_is_paper_grouped_and_stratified():
    train, val = split_grouped(_rows(), eval_ratio=0.2, seed=1)
    assert len(train) + len(val) == 60 and 6 <= len(val) <= 18
    assert not ({r["seed_paper_id"] for r in train} & {r["seed_paper_id"] for r in val})
    assert {r["domain"] for r in val} == {"LLM", "RAG", "Agentic AI"}
    assert check_split(train, val).ok


def test_check_split_catches_paper_and_question_leaks():
    rows = _rows(4, 2)
    rep = check_split(rows[:6], rows[5:])
    assert any("both train and val" in e for e in rep.errors)
    dup = dict(rows[0], id="dup", seed_paper_id="PX")
    assert any("near-duplicates" in e for e in check_split(rows[:6], [dup]).errors)


def test_handover_manifest_and_verification(tmp_path):
    train, val = split_grouped(_rows(), 0.2, 1)
    write_handover(tmp_path, train, val, check_split(train, val), source="data/peft/dataset.jsonl")
    m = json.loads((tmp_path / "handover_manifest.json").read_text())
    assert m["validation"]["ok"] and m["files"]["train.jsonl"]["examples"] == len(train)
    assert "PASSED" in (tmp_path / "HANDOVER.md").read_text()
    assert verify_handover(tmp_path).ok
    with (tmp_path / "train.jsonl").open("a") as fh:          # tampering is detected
        fh.write(json.dumps(train[0]) + "\n")
    assert not verify_handover(tmp_path).ok


def test_split_cli(tmp_path):
    from researchpilot.peft import data
    from researchpilot.peft.data import write_jsonl

    src = write_jsonl(_rows(), tmp_path / "dataset.jsonl")
    assert data.main(["split", str(src), "--out-dir", str(tmp_path / "out"), "--eval-sets"]) == 0
    assert data.main(["verify-handover", str(tmp_path / "out"), "--eval-sets"]) == 0


def test_train_with_val_file(tiny_model_dir, chunks, tmp_path):
    from researchpilot.peft import train
    from researchpilot.peft.data import make_sample, write_jsonl

    rows = make_sample(chunks, n_papers=6, seed=2)
    for r in rows:
        r["seed_paper_id"] = r["evidence"][0]["paper_id"] + r["id"]
    tr, va = rows[:-2], rows[-2:]
    out = tmp_path / "a"
    rc = train.main(["--data", str(write_jsonl(tr, tmp_path / "t.jsonl")), "--val", str(write_jsonl(va, tmp_path / "v.jsonl")),
                     "--out", str(out), "--base-model", str(tiny_model_dir), "--method", "lora", "--max-steps", "1",
                     "--grad-accum", "1", "--max-len", "100000", "--eval-sets"])
    assert rc == 0
    meta = json.loads((out / "training_meta.json").read_text())
    assert meta["dataset"]["val_source"] == "file" and meta["dataset"]["eval"] == 2
