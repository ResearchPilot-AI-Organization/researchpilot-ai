# PEFT dataset handover

Validation: **PASSED** · split: paper-grouped, domain-stratified · teacher(s): Qwen/Qwen2.5-3B-Instruct

| File | Examples | Papers | Abstention share | Domains | SHA-256 |
|---|---|---|---|---|---|
| train.jsonl | 192 | 119 | 0.641 | {'Agentic AI': 61, 'LLM': 70, 'RAG': 61} | `21afd37a4eaa50c5…` |
| val.jsonl | 23 | 13 | 0.696 | {'Agentic AI': 8, 'LLM': 8, 'RAG': 7} | `b1bfd415695e3e69…` |

Receiver check:
```bat
python -m researchpilot.peft.data verify-handover /content/peft
```
Train:
```bat
python -m researchpilot.peft.train --data /content/peft/train.jsonl --val /content/peft/val.jsonl
```
