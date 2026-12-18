"""LoRA / QLoRA fine-tuning of the generator LLM (Member 2, PEFT phase).

Base model: Qwen/Qwen2.5-3B-Instruct (the team's generator; see intelligence/model_factory.py).
Training examples are rendered with Member 3's QA prompt (see peft/data.py), and the loss is
computed on the assistant answer only.

    # QLoRA (4-bit, fits an 8 GB GPU or a free Colab T4)
    python -m researchpilot.peft.train --data data/peft/train.jsonl --out adapters/qwen2.5-3b-researchpilot

    # plain LoRA (bf16/fp16, needs ~16 GB)
    python -m researchpilot.peft.train --data data/peft/train.jsonl --method lora

    # check data + tokenization only (downloads the tokenizer, no training)
    python -m researchpilot.peft.train --data data/peft/train.jsonl --dry-run

Output folder: the LoRA adapter (adapter_config.json, adapter_model.safetensors), the
tokenizer, and training_meta.json (hyper-parameters, dataset hash, losses, versions).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .data import dataset_hash, load_eval_questions, load_jsonl, split, to_messages, validate

log = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
QWEN_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class TrainConfig:
    base_model: str = DEFAULT_BASE_MODEL
    method: str = "qlora"                 # "qlora" (4-bit base) | "lora" (16-bit base)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(QWEN_TARGET_MODULES))
    learning_rate: float = 2e-4
    epochs: float = 2.0
    batch_size: int = 1
    grad_accum: int = 8
    max_len: int = 2048                   # tokens per example (prompt + answer); longer ones are skipped
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    lr_scheduler: str = "cosine"
    eval_ratio: float = 0.1
    seed: int = 42
    logging_steps: int = 10
    gradient_checkpointing: bool = True
    max_steps: int = -1                   # >0 overrides epochs (smoke tests)


# --------------------------------------------------------------------------- tokenization
def _ids(result: Any) -> list[int]:
    """apply_chat_template returns a list (transformers 4) or a BatchEncoding/dict (transformers 5)."""
    if hasattr(result, "keys") and "input_ids" in result:
        result = result["input_ids"]
    if result and isinstance(result[0], list):
        result = result[0]
    return list(result)


def encode(messages: list[dict[str, str]], tokenizer, max_len: int) -> dict[str, list[int]] | None:
    """Token ids + labels with the prompt masked (-100): loss only on the assistant answer."""
    prompt = _ids(tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=True))
    full = _ids(tokenizer.apply_chat_template(messages, tokenize=True))
    if full[:len(prompt)] != prompt:  # template doesn't extend the prompt: locate the answer start
        raise ValueError("chat template: full conversation does not start with the generation prompt")
    if len(full) > max_len or len(full) <= len(prompt):
        return None
    return {"input_ids": full, "attention_mask": [1] * len(full),
            "labels": [-100] * len(prompt) + full[len(prompt):]}


class _ListDataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def tokenize_rows(rows: Sequence[dict[str, Any]], tokenizer, max_len: int) -> tuple[list[dict], int, list[int]]:
    out, skipped, lengths = [], 0, []
    for r in rows:
        enc = encode(to_messages(r), tokenizer, max_len)
        if enc is None:
            skipped += 1
            continue
        lengths.append(len(enc["input_ids"]))
        out.append(enc)
    return out, skipped, lengths


def make_collator(pad_id: int):
    import torch

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        width = max(len(b["input_ids"]) for b in batch)
        pad = lambda seq, v: seq + [v] * (width - len(seq))  # noqa: E731
        return {"input_ids": torch.tensor([pad(b["input_ids"], pad_id) for b in batch]),
                "attention_mask": torch.tensor([pad(b["attention_mask"], 0) for b in batch]),
                "labels": torch.tensor([pad(b["labels"], -100) for b in batch])}

    return collate


# --------------------------------------------------------------------------- model
def _compute_dtype():
    import torch

    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_base(cfg: TrainConfig):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = _compute_dtype()
    kwargs: dict[str, Any] = {"dtype": dtype}
    if cfg.method == "qlora":
        if not torch.cuda.is_available():
            raise SystemExit("QLoRA needs an NVIDIA GPU (bitsandbytes 4-bit). Use Colab, or --method lora on CPU for tiny tests.")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)
    return model, tokenizer


def add_lora(model, cfg: TrainConfig):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if cfg.method == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    elif cfg.gradient_checkpointing:
        if hasattr(model, "activation_checkpointing_enable"):      # transformers >= 5.2x
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=cfg.target_modules, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("trainable params: %s / %s (%.2f%%)", f"{trainable:,}", f"{total:,}", 100 * trainable / total)
    return model, {"trainable_params": trainable, "total_params": total}


# --------------------------------------------------------------------------- training
def train(cfg: TrainConfig, rows: Sequence[dict[str, Any]], out_dir: str | Path,
          model=None, tokenizer=None, val_rows: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    import torch
    from transformers import Trainer, TrainingArguments

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if model is None or tokenizer is None:
        model, tokenizer = load_base(cfg)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    train_rows, eval_rows = (list(rows), list(val_rows)) if val_rows is not None else split(rows, cfg.eval_ratio, cfg.seed)
    train_ds, skipped_tr, lengths = tokenize_rows(train_rows, tokenizer, cfg.max_len)
    eval_ds, skipped_ev, _ = tokenize_rows(eval_rows, tokenizer, cfg.max_len)
    if not train_ds:
        raise SystemExit(f"No training examples fit max_len={cfg.max_len}")
    log.info("train=%d eval=%d skipped(too long)=%d", len(train_ds), len(eval_ds), skipped_tr + skipped_ev)

    model, params = add_lora(model, cfg)
    dtype = _compute_dtype()
    steps_per_epoch = math.ceil(len(train_ds) / (cfg.batch_size * cfg.grad_accum))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else max(1, int(steps_per_epoch * cfg.epochs))
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler,
        warmup_steps=int(total_steps * cfg.warmup_ratio),
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        eval_strategy="epoch" if eval_ds and cfg.max_steps <= 0 else "no",
        save_strategy="no",
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        optim="paged_adamw_8bit" if cfg.method == "qlora" else "adamw_torch",
        report_to="none",
        seed=cfg.seed,
        remove_unused_columns=False,
        dataloader_pin_memory=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=args, train_dataset=_ListDataset(train_ds),
                      eval_dataset=_ListDataset(eval_ds) if eval_ds else None,
                      data_collator=make_collator(pad_id), processing_class=tokenizer)
    t0 = time.perf_counter()
    result = trainer.train()
    metrics = {"train_loss": round(float(result.training_loss), 4), "steps": int(result.global_step),
               "runtime_s": round(time.perf_counter() - t0, 1)}
    if eval_ds:
        metrics["eval_loss"] = round(float(trainer.evaluate()["eval_loss"]), 4)

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    meta = {"created": datetime.now().isoformat(timespec="seconds"), "config": asdict(cfg),
            "dataset": {"n_examples": len(rows), "hash": dataset_hash(rows),
                        "val_source": "file" if val_rows is not None else f"random {cfg.eval_ratio:.0%}",
                        "val_hash": dataset_hash(val_rows) if val_rows is not None else None, "train": len(train_ds),
                        "eval": len(eval_ds), "skipped_too_long": skipped_tr + skipped_ev,
                        "max_tokens": max(lengths), "mean_tokens": round(sum(lengths) / len(lengths), 1)},
            "metrics": metrics, **params, "versions": _versions()}
    (out_dir / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("adapter saved to %s  %s", out_dir, metrics)
    return meta


def _versions() -> dict[str, str]:
    out = {}
    for mod in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    return out


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    d = TrainConfig()
    ap = argparse.ArgumentParser(prog="python -m researchpilot.peft.train", description="LoRA/QLoRA fine-tuning")
    ap.add_argument("--data", required=True, help="JSONL in the dataset contract (see peft/data.py)")
    ap.add_argument("--val", default=None, help="held-out JSONL (from 'peft.data split'); default: random 10%% of --data")
    ap.add_argument("--out", default="adapters/qwen2.5-3b-researchpilot")
    ap.add_argument("--base-model", default=d.base_model)
    ap.add_argument("--method", choices=["qlora", "lora"], default=d.method)
    ap.add_argument("--r", type=int, default=d.lora_r)
    ap.add_argument("--alpha", type=int, default=d.lora_alpha)
    ap.add_argument("--dropout", type=float, default=d.lora_dropout)
    ap.add_argument("--lr", type=float, default=d.learning_rate)
    ap.add_argument("--epochs", type=float, default=d.epochs)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--grad-accum", type=int, default=d.grad_accum)
    ap.add_argument("--max-len", type=int, default=d.max_len)
    ap.add_argument("--max-steps", type=int, default=d.max_steps)
    ap.add_argument("--eval-ratio", type=float, default=d.eval_ratio)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--eval-sets", nargs="*", default=["eval/gold_queries.jsonl", "eval/hard_queries.jsonl"],
                    help="questions that must not appear in training data")
    ap.add_argument("--allow-warnings", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="validate + tokenize only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    cfg = TrainConfig(base_model=args.base_model, method=args.method, lora_r=args.r, lora_alpha=args.alpha,
                      lora_dropout=args.dropout, learning_rate=args.lr, epochs=args.epochs,
                      batch_size=args.batch_size, grad_accum=args.grad_accum, max_len=args.max_len,
                      max_steps=args.max_steps, eval_ratio=args.eval_ratio, seed=args.seed)
    rows = load_jsonl(args.data)
    val_rows = load_jsonl(args.val) if args.val else None
    if val_rows is not None:
        from .data import check_split

        rep = check_split(rows, val_rows, load_eval_questions(args.eval_sets))
    else:
        rep = validate(rows, load_eval_questions(args.eval_sets))
    print(rep.summary())
    if not rep.ok:
        return 1
    if args.dry_run:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg.base_model)
        enc, skipped, lengths = tokenize_rows(rows, tok, cfg.max_len)
        print(f"tokenized {len(enc)} examples, skipped {skipped} longer than {cfg.max_len} tokens; "
              f"max {max(lengths) if lengths else 0}, mean {sum(lengths) / max(len(lengths), 1):.0f} tokens")
        return 0
    meta = train(cfg, rows, args.out, val_rows=val_rows)
    print(json.dumps(meta["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
