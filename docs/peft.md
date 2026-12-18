# PEFT phase: LoRA / QLoRA fine-tuning — `researchpilot.peft`

Owner: **Member 2** (fine-tuning) · Dataset: **Member 1** · Adapter integration and evaluation: **Member 3**

**Goal:** adapt the generator, `Qwen/Qwen2.5-3B-Instruct` (the team's base LLM), so that it answers only from the numbered passages, cites them as `[n]`, and abstains with `INSUFFICIENT_EVIDENCE:` when the evidence is insufficient. Training examples are rendered with **Member 3's QA prompt**, which is exactly what the pipeline sends at inference time. A test checks this parity.

```
src/researchpilot/peft/
  build_dataset.py  builds the training set from the corpus (teacher LLM + retriever + cleaning/filtering)
  data.py    dataset contract, validation (incl. eval-set leakage check), grouped split, handover, prompt formatting
  train.py   QLoRA / LoRA training (loss on the answer only), saves the adapter + training_meta.json
  infer.py   attach_adapter() for model_factory; command-line smoke test with retrieval + citations
notebooks/peft_qlora_colab.ipynb   end-to-end training on a free Colab T4
tests/peft/                        12 tests (a tiny Qwen2 model trains on CPU, offline)
```

## 1. Dataset contract (for Member 1)

JSONL, one example per line:

```json
{"id": "train-0001",
 "question": "How does Self-RAG decide when to retrieve?",
 "evidence": [
   {"chunk_id": "2310.11511v1_p4_c2", "paper_id": "2310.11511v1", "title": "Self-RAG: ...",
    "text": "...", "page_start": 4, "page_end": 4}
 ],
 "answer": "Self-RAG trains the model to emit reflection tokens that decide when to retrieve [1][3].",
 "domain": "RAG",
 "source": "member1"}
```

| Rule | Why |
|---|---|
| `evidence` is in prompt order; passage *i* is cited as `[i]` | Same numbering as `to_evidence` / `resolve_citations` |
| `answer` cites only `[1]`…`[len(evidence)]` | Invalid markers are rejected |
| About 15–25% of examples start with `INSUFFICIENT_EVIDENCE:` and then say what the passages do cover | Teaches abstention, so the adapter won't hallucinate |
| Questions must **not** come from `eval/gold_queries.jsonl` or `eval/hard_queries.jsonl` | Training on evaluation questions would invalidate the results; validation rejects overlaps |
| Evidence passages can come from `python -m researchpilot.retrieval search "<q>" -k 5 --json` | Train on the same kind of evidence the retriever returns, including imperfect passages |
| 300–1,000+ examples, balanced over LLM / RAG / Agentic AI | Enough for LoRA on a 3B model |

Rows already in chat format (`{"messages": [{"role", "content"}, ...]}`) are also accepted.

Check a file:
```bat
python -m researchpilot.peft.data validate data/peft/train.jsonl
```

### Building the dataset

```bat
set PYTHONPATH=src
python -m researchpilot.peft.build_dataset --n 600 --out data/peft/dataset.jsonl
python -m researchpilot.peft.data split data/peft/dataset.jsonl --out-dir data/peft
```
The first command builds the examples. It's resumable, and takes about 2 hours on a GPU with local Qwen. The second validates them, splits them, and writes the handover files.

How each example is made:
1. A passage is sampled. Sampling is balanced across papers and skips reference lists and passages used in the evaluation labels.
2. The **teacher** LLM writes a question about the passage. The question is rejected if it overlaps a gold or hard evaluation question.
3. **Your retriever** fetches the real top-5 evidence for the question. If retrieval missed the source passage, it is inserted, so every answerable example really is answerable.
4. The teacher answers using **Member 3's QA prompt**. The answer is cleaned of the defects seen in the Qwen run: leading `[1][2]`, copied passage headers, repeated sentences and truncated endings. It is kept only if every marker is valid, it cites the source passage, and it is 15–300 words long.
5. About 20% of examples are **abstentions**: evidence from other papers, answered with `INSUFFICIENT_EVIDENCE:`.

The teacher defaults to `RP_LLM_PROVIDER`/`RP_LLM_MODEL` (local Qwen2.5-3B). `--provider anthropic` gives a stronger teacher, with better targets, if the team has an API key. With Qwen-3B as the teacher, the filtering step is what keeps the targets clean.

The **split** puts all examples from one paper on the same side (no paper appears in both train and val) and is stratified by domain. It checks each file against the contract, cross-split paper overlap, near-duplicate questions and evaluation leakage. It writes `train.jsonl`, `val.jsonl`, `handover_manifest.json` (SHA-256 per file) and `HANDOVER.md`.

**Handover:** send the four files. The receiver runs:
```bat
python -m researchpilot.peft.data verify-handover data/peft
python -m researchpilot.peft.train --data data/peft/train.jsonl --val data/peft/val.jsonl
```

## 2. Training (Member 2)

**Colab (recommended):** open `notebooks/peft_qlora_colab.ipynb`, choose a T4 GPU, upload `train.jsonl`, `val.jsonl` and `handover_manifest.json`, and run all cells.

**Local NVIDIA GPU (8 GB+), Windows or Linux:**
```bat
pip install -r requirements-peft.txt
set PYTHONPATH=src
python -m researchpilot.peft.train --data data/peft/train.jsonl --dry-run
python -m researchpilot.peft.train --data data/peft/train.jsonl --out adapters/qwen2.5-3b-researchpilot
```
The first command only checks tokenization; the second trains.

| Setting | Default | Notes |
|---|---|---|
| method | `qlora` | 4-bit NF4 base with double quantization; `--method lora` uses a 16-bit base (about 16 GB) |
| r / alpha / dropout | 16 / 32 / 0.05 | Applied to `q,k,v,o,gate,up,down` projections |
| learning rate / schedule | 2e-4, cosine, 3% warmup | |
| epochs / effective batch | 2 / 8 (1 × 8 gradient accumulation) | Use `--epochs 3` for fewer than 500 examples |
| max_len | 2048 tokens | Longer examples are skipped and counted in `training_meta.json` |
| loss | answer tokens only | The prompt is masked with -100 |
| held-out split | `--val val.jsonl` (paper-grouped split); otherwise 10% random (seed 42) | `eval_loss` is reported per epoch |

To test the pipeline before Member 1's data exists (synthetic, **not** for the final adapter):
```bat
python -m researchpilot.peft.data sample --out data/peft/sample.jsonl
python -m researchpilot.peft.train --data data/peft/sample.jsonl --max-steps 20
```

The output in `adapters/qwen2.5-3b-researchpilot/` contains `adapter_config.json`, `adapter_model.safetensors`, the tokenizer files and `training_meta.json`, which records the hyper-parameters, dataset hash, train and eval loss, trainable parameter count and library versions.

## 3. Adapter handoff (for Member 3)

Add one line in `intelligence/model_factory._huggingface`, right after `hf_model = AutoModelForCausalLM.from_pretrained(...)`:
```python
from researchpilot.peft.infer import attach_adapter
hf_model = attach_adapter(hf_model, os.getenv("RP_LLM_ADAPTER"))   # no-op when unset
```
Then every pipeline can switch the adapter on or off with one environment variable:
```bat
set RP_LLM_ADAPTER=adapters/qwen2.5-3b-researchpilot
python scripts/run_baseline.py           # traditional RAG + adapter
python scripts/run_agentic.py            # agentic RAG + adapter
```
That gives the full comparison on one base model, with the same questions and the same `ResearchResponse` metrics (grounded rate, invalid citation markers, abstention rate):

| | Base Qwen2.5-3B | + LoRA adapter |
|---|---|---|
| Traditional RAG | A | C |
| Agentic RAG | B | D |

Quick manual check:
```bat
python -m researchpilot.peft.infer --question "How does Self-RAG decide when to retrieve?"
python -m researchpilot.peft.infer --question "How does Self-RAG decide when to retrieve?" --no-adapter
```
The first answers with the adapter, the second with the base model.
