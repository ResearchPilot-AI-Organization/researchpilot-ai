"""Use a trained LoRA/QLoRA adapter.

For Member 3 (adapter integration), one line in model_factory._huggingface, after hf_model is loaded:

    from researchpilot.peft.infer import attach_adapter
    hf_model = attach_adapter(hf_model, os.getenv("RP_LLM_ADAPTER"))    # no-op when unset

Smoke test from the command line (retrieves evidence with Member 2's retriever, answers with
Member 3's prompt, resolves citations):

    python -m researchpilot.peft.infer --adapter adapters/qwen2.5-3b-researchpilot \\
        --question "How does Self-RAG decide when to retrieve?"
    python -m researchpilot.peft.infer --question "..." --no-adapter      # same question, base model
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .data import prompt_messages


def adapter_base_model(adapter_dir: str | Path) -> str | None:
    cfg = Path(adapter_dir) / "adapter_config.json"
    return json.loads(cfg.read_text(encoding="utf-8")).get("base_model_name_or_path") if cfg.exists() else None


def attach_adapter(hf_model, adapter_dir: str | Path | None, merge: bool = False):
    """Load a PEFT adapter onto an already-loaded base model. Returns the model unchanged if adapter_dir is empty."""
    if not adapter_dir:
        return hf_model
    from peft import PeftModel

    model = PeftModel.from_pretrained(hf_model, str(adapter_dir))
    model.eval()
    return model.merge_and_unload() if merge else model


def load_model(adapter_dir: str | Path | None = None, base_model: str | None = None, four_bit: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = base_model or (adapter_base_model(adapter_dir) if adapter_dir else None) or "Qwen/Qwen2.5-3B-Instruct"
    kwargs: dict[str, Any] = {"dtype": "auto"}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if four_bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir if adapter_dir and (Path(adapter_dir) / "tokenizer_config.json").exists() else base)
    model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
    return attach_adapter(model, adapter_dir), tokenizer


def generate(model, tokenizer, messages: Sequence[dict[str, str]], max_new_tokens: int = 512) -> str:
    import torch

    enc = tokenizer.apply_chat_template(list(messages), add_generation_prompt=True, return_tensors="pt", return_dict=True)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def answer(model, tokenizer, question: str, passages: Sequence[Any], max_new_tokens: int = 512) -> dict[str, Any]:
    from researchpilot.intelligence.citations import resolve_citations, to_evidence

    text = generate(model, tokenizer, prompt_messages(question, passages), max_new_tokens)
    citations, invalid = resolve_citations(text, to_evidence(passages))
    return {"answer": text, "citations": [c.reference for c in citations], "invalid_markers": invalid}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m researchpilot.peft.infer")
    ap.add_argument("--adapter", default="adapters/qwen2.5-3b-researchpilot")
    ap.add_argument("--no-adapter", action="store_true", help="answer with the base model (comparison)")
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--question", required=True)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args(argv)

    from researchpilot.retrieval import get_retriever

    passages = [p.to_dict() for p in get_retriever().search(args.question, top_k=args.k)]
    model, tok = load_model(None if args.no_adapter else args.adapter, args.base_model, args.four_bit)
    out = answer(model, tok, args.question, passages, args.max_new_tokens)
    print(out["answer"])
    print()
    for ref in out["citations"]:
        print("  " + ref)
    if out["invalid_markers"]:
        print("  invalid citation markers:", out["invalid_markers"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
