"""PEFT phase tests: dataset contract, prompt parity with Member 3, label masking, training + adapter."""

import json

import pytest

from researchpilot.peft.data import (
    INSUFFICIENT_TAG, load_jsonl, make_sample, markers, prompt_messages, to_messages, validate, write_jsonl,
)

P = [{"chunk_id": f"c{i}", "paper_id": "2310.11511v1", "title": "Self-RAG", "text": f"passage text {i} about retrieval",
      "page_start": i, "page_end": i} for i in range(1, 4)]


def ex(**kw):
    base = {"id": "e1", "question": "How does Self-RAG decide when to retrieve?", "evidence": P,
            "answer": "It emits reflection tokens [1][3]."}
    return {**base, **kw}


# ------------------------------------------------------------------ contract / validation
def test_markers_parse_like_member3():
    assert markers("a [1][3] b [2-4] c [1, 2]") == [1, 3, 2, 3, 4, 1, 2]


def test_validate_good_and_bad_examples():
    rep = validate([ex(), ex(id="e2", answer=f"{INSUFFICIENT_TAG} passages cover X [2].")])
    assert rep.ok and rep.stats["insufficient_share"] == 0.5
    bad = validate([ex(answer="claim [7]"), ex(answer=""), ex(id="e1", evidence="nope")])
    msgs = " ".join(bad.errors)
    assert "cites [7]" in msgs and "empty answer" in msgs and "duplicate ids" in msgs and "must be a list" in msgs


def test_validate_detects_eval_leakage():
    rep = validate([ex()], eval_questions=["How does Self-RAG decide when to retrieve?"])
    assert not rep.ok and "overlaps an evaluation question" in rep.errors[0]
    assert validate([ex(question="What are rerankers?")], eval_questions=["How does Self-RAG decide?"]).ok


def test_warns_when_no_abstention_examples():
    assert any("abstain" in w for w in validate([ex()]).warnings)


def test_chat_format_passthrough():
    row = {"id": "c", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                                   {"role": "assistant", "content": "a [1]"}]}
    assert validate([row]).ok and to_messages(row)[-1]["role"] == "assistant"
    assert not validate([{"id": "d", "messages": [{"role": "user", "content": "u"}]}]).ok


# ------------------------------------------------------------------ prompt parity with Member 3
def test_training_prompt_is_member3_inference_prompt():
    from researchpilot.intelligence.citations import to_evidence
    from researchpilot.intelligence.prompts import QA_PROMPT, SYSTEM_PROMPT, format_context

    msgs = to_messages(ex())
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    expected_user = QA_PROMPT.format_messages(question=ex()["question"], context=format_context(to_evidence(P)))[1].content
    assert msgs[1]["content"] == expected_user and "[1] Self-RAG (2310.11511v1, p. 1" in expected_user
    assert msgs[2]["content"] == "It emits reflection tokens [1][3]."
    assert prompt_messages(ex()["question"], P) == msgs[:2]


# ------------------------------------------------------------------ synthetic sample
def test_make_sample_is_valid_and_not_from_eval_sets(chunks):
    rows = make_sample(chunks, n_papers=6, seed=1, insufficient_share=0.4)
    rep = validate(rows, eval_questions=["How does Self-RAG decide when to retrieve?"])
    assert rep.ok, rep.summary()
    assert all(r["source"] == "synthetic_smoke" for r in rows)
    assert any(r["answer"].startswith(INSUFFICIENT_TAG) for r in rows)
    assert any(markers(r["answer"]) and not r["answer"].startswith(INSUFFICIENT_TAG) for r in rows)


def test_jsonl_roundtrip(tmp_path):
    p = write_jsonl([ex(), ex(id="e2")], tmp_path / "d" / "x.jsonl")
    assert [r["id"] for r in load_jsonl(p)] == ["e1", "e2"]


# ------------------------------------------------------------------ tokenization + training (tiny model, CPU)
def test_label_masking_trains_only_on_answer(tiny_model_dir, chunks):
    from transformers import AutoTokenizer

    from researchpilot.peft.train import encode

    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    msgs = to_messages(make_sample(chunks, n_papers=2, seed=3, insufficient_share=0)[0])
    enc = encode(msgs, tok, max_len=100_000)
    n_prompt = sum(1 for x in enc["labels"] if x == -100)
    answer_ids = [x for x in enc["labels"] if x != -100]
    assert n_prompt > 0 and answer_ids == enc["input_ids"][n_prompt:]
    content_ids = tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"]
    assert answer_ids[:len(content_ids)] == content_ids        # loss covers exactly the answer...
    assert tok.eos_token_id in answer_ids[len(content_ids):]   # ...plus end-of-turn, so the model learns to stop
    assert encode(msgs, tok, max_len=10) is None          # too long -> skipped


def test_train_cli_lora_end_to_end_and_adapter_inference(tiny_model_dir, chunks, tmp_path):
    from researchpilot.peft import infer, train

    data = write_jsonl(make_sample(chunks, n_papers=6, seed=2), tmp_path / "train.jsonl")
    out = tmp_path / "adapter"
    rc = train.main(["--data", str(data), "--out", str(out), "--base-model", str(tiny_model_dir),
                     "--method", "lora", "--max-steps", "2", "--grad-accum", "1", "--max-len", "100000",
                     "--eval-sets"])
    assert rc == 0
    assert (out / "adapter_config.json").exists() and (out / "adapter_model.safetensors").exists()
    meta = json.loads((out / "training_meta.json").read_text())
    assert meta["metrics"]["steps"] == 2 and meta["config"]["method"] == "lora"
    assert 0 < meta["trainable_params"] < meta["total_params"]
    assert infer.adapter_base_model(out) == str(tiny_model_dir)

    model, tok = infer.load_model(out)
    from peft import PeftModel
    assert isinstance(model, PeftModel)
    res = infer.answer(model, tok, "What does the retrieval paper propose?", make_sample(chunks, 2, seed=2)[0]["evidence"],
                       max_new_tokens=5)
    assert set(res) == {"answer", "citations", "invalid_markers"}


def test_attach_adapter_noop_and_qlora_requires_gpu(tiny_model_dir, chunks, tmp_path):
    import torch

    from researchpilot.peft import infer, train

    sentinel = object()
    assert infer.attach_adapter(sentinel, None) is sentinel
    if not torch.cuda.is_available():
        data = write_jsonl(make_sample(chunks, 4), tmp_path / "t.jsonl")
        with pytest.raises(SystemExit, match="NVIDIA GPU"):
            train.main(["--data", str(data), "--base-model", str(tiny_model_dir), "--method", "qlora", "--eval-sets"])


def test_data_cli_validate_exit_codes(tmp_path):
    from researchpilot.peft import data

    good = write_jsonl([ex(), ex(id="e2", answer=f"{INSUFFICIENT_TAG} no [1].")], tmp_path / "g.jsonl")
    bad = write_jsonl([ex(answer="x [9]")], tmp_path / "b.jsonl")
    assert data.main(["validate", str(good), "--eval-sets"]) == 0
    assert data.main(["validate", str(bad), "--eval-sets"]) == 1
