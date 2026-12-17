"""PEFT phase (Member 2): LoRA / QLoRA fine-tuning of the generator LLM (Qwen2.5-3B-Instruct).

data.py   dataset contract, validation (incl. eval-set leakage check), Member 3 prompt formatting
train.py  python -m researchpilot.peft.train --data data/peft/train.jsonl
infer.py  attach_adapter() for Member 3's model factory; python -m researchpilot.peft.infer --question ...
"""
