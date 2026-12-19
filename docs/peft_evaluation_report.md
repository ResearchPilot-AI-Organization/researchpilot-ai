# ResearchPilot AI — PEFT Adapter Integration and Comparative Evaluation

## 1. Objective

This experiment evaluates the effect of parameter-efficient fine-tuning (PEFT) on the scientific question-answering generator in ResearchPilot AI. The original Qwen2.5-3B-Instruct model is compared with the same base model equipped with the project's trained QLoRA adapter. The aim is to examine citation handling, evidence-grounded response behavior, abstention, inference latency and execution reliability.

## 2. Adapter and training configuration

The adapter was trained by the project team and distributed through the GitHub release `adapter-v1`. The evaluation integrates the existing adapter rather than retraining it.

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-3B-Instruct |
| Fine-tuning method | QLoRA |
| Adapter rank / alpha | 16 / 32 |
| Target layers | Attention and MLP projections |
| Dataset size | 215 examples (192 training, 23 validation) |
| Training examples used | 181 (11 excluded for exceeding 2,048 tokens) |
| Training epochs | 2 |
| Reported training loss | 0.215 |
| Reported validation loss | 0.103 |
| Reported abstention examples | 64% of dataset |

Training figures are taken from the adapter handoff metadata and release description. Training and validation losses characterize the fine-tuning objective; they are not measures of downstream answer correctness.

The adapter is loaded through the model factory using `RP_LLM_ADAPTER=adapters/qwen2.5-3b-researchpilot`. When no adapter is configured, the base model can be used. The archived adapter contains model weights, adapter configuration, tokenizer assets and training metadata. Local integration was smoke-tested successfully before the full evaluation.

## 3. Evaluation methodology

The comparison script (`scripts/compare_peft.py`) was run on two question sets. Both variants used the same named base model and question files.

| Dataset | Questions | Outputs (both variants) | Run ID |
|---|---:|---:|---|
| Standard: `eval/baseline_questions.json` | 12 | 24 | 20261219T1128966564Z |
| Hard: `eval/hard_questions.json` | 29 | 58 | 20261219T1112941348Z |
| Total | 41 | 82 | |

The hard questions are typically abbreviated, vague or keyword-oriented. The two sets are not necessarily independent samples of scientific topics. For each run, the saved `answers.jsonl` records were summarized without regenerating answers.

Metrics:
- **Citation coverage:** proportion of successfully executed responses with at least one resolved citation.
- **Invalid citation markers:** total number of unresolved numerical markers recorded by the citation resolver.
- **Grounded rate:** proportion of responses marked `grounded` by the existing pipeline. This is an operational indicator, not an independent semantic assessment of each claim.
- **Abstention rate:** proportion with the `insufficient_evidence` flag set. Natural-language refusals may be missed if the output format is not recognized.
- **Mean latency:** arithmetic mean of recorded response latency in seconds.
- **Execution errors:** count of records with an execution error.

The comparison evaluates the recorded generator configurations; it does not by itself establish the performance of every combination of traditional RAG, agentic RAG, verification and human review with and without PEFT. Identical retrieved evidence, decoding settings and absence of training/evaluation leakage should be confirmed from the artifacts before making stronger causal claims.

## 4. Results

### 4.1 Standard questions (n = 12 per model)

| Metric | Base Qwen | QLoRA-adapted Qwen |
|---|---:|---:|
| Citation coverage | 83.3% (10/12) | 66.7% (8/12) |
| Invalid citation markers | 0 | 0 |
| Grounded rate | 83.3% (10/12) | 66.7% (8/12) |
| Abstention rate | 0.0% (0/12) | 0.0% (0/12) |
| Mean latency | 8.554 s | 8.647 s |
| Execution errors | 0 | 0 |

### 4.2 Hard questions (n = 29 per model)

| Metric | Base Qwen | QLoRA-adapted Qwen |
|---|---:|---:|
| Citation coverage | 82.8% (24/29) | 96.6% (28/29) |
| Invalid citation markers | 0 | 2 |
| Grounded rate | 72.4% (21/29) | 41.4% (12/29) |
| Abstention rate | 20.7% (6/29) | 55.2% (16/29) |
| Mean latency | 8.246 s | 8.028 s |
| Execution errors | 0 | 0 |

On standard questions, fine-tuning reduced citation coverage and the grounded rate by 16.7 percentage points. On hard questions, citation coverage increased by 13.8 percentage points, while the grounded rate fell by 31.0 percentage points and abstention increased by 34.5 percentage points. Two invalid citation markers were detected in the fine-tuned outputs. The measured latency differences were small (less than 0.25 seconds in either set); no statistical equivalence or speed advantage is established.

All 82 recorded inferences completed without execution errors. Execution success is not equivalent to answer correctness.

## 5. Qualitative observations

- **LoRA parameter efficiency:** the fine-tuned output gave a more developed explanation of low-rank weight updates than the base output, which largely reproduced a truncated passage. The adapted answer still did not clearly explain frozen pretrained weights, so neither output fully satisfied the question.
- **RAG and hallucinations:** both configurations reported that the retrieved passages did not directly address whether RAG stops hallucinations. This illustrates the limitations of retrieval evidence; adapting the generator does not independently repair retrieval.
- **Agent benchmarks and autonomous agents:** the adapted model often listed retrieved papers while stating that the passages were insufficient. Citations in refusals should not be equated with successful answers.
- **Adaptive search:** one adapted output used numerical citation markers 23 and 39, apparently carried over from the source paper rather than the five numbered evidence passages. The resolver recorded two invalid markers.

The relatively high proportion of abstention examples in the training dataset may have encouraged conservative answer generation. However, the present experiment does not establish causation or determine how many abstentions are unjustified. An evidence-aware independent assessment is required to distinguish appropriate refusal from over-abstention.

## 6. Limitations and recommended configuration

This evaluation uses small question sets and automatic structural indicators. Citation presence does not prove correct citation-to-claim alignment, and the pipeline's grounded flag does not independently establish scientific faithfulness. No separate human or external judge evaluation of all PEFT outputs has yet been established, and no confidence intervals or significance tests are reported.

The base model is recommended as the default for the current demonstration, while retaining the trained adapter as an optional configuration. With the adapter and required dependencies installed, the question-box Model selector allows either configuration per question without restarting the server (see [UI documentation](ui.md)). This recommendation is based on the measured grounded and abstention rates, not a claim that the base model is universally more accurate. Hybrid verification and human approval remain important safeguards.

Future improvements include auditing abstention labels and dataset balance, checking training/evaluation overlap, comparing all pipeline/model combinations under matched evidence, expanding held-out evaluation, and assessing semantic faithfulness, citation correctness and appropriate abstention with an independent rubric.

## 7. Reproducibility

From the project root with the required dependencies and retrieval index available:

```bash
PYTHONPATH=src python scripts/compare_peft.py \
  --adapter adapters/qwen2.5-3b-researchpilot \
  --questions eval/baseline_questions.json

PYTHONPATH=src python scripts/compare_peft.py \
  --adapter adapters/qwen2.5-3b-researchpilot \
  --questions eval/hard_questions.json
```

The original results are stored under:
- `eval/results/peft_comparison/20261219T1128966564Z/` (standard)
- `eval/results/peft_comparison/20261219T1112941348Z/` (hard)

Each contains `answers.jsonl`, `summary.json` and the subsequently calculated `metrics_summary.json`. Retain the run identifiers and both model configurations when reporting results. Both folders are tracked under `eval/results/peft_comparison/`, so the recorded outputs and metrics can be inspected from a fresh clone.

An independent repeat of the standard comparison, run on a second machine with the same adapter and questions, is committed as `eval/results/peft_comparison/20261219T1137292995Z/` and scored with `scripts/score_peft_comparison.py` (`comparison.md`, `metrics.json`). It shows the same direction: grounded rate 91.7% (base) versus 75.0% (adapter), a 16.7-point drop, with no abstentions and no invalid citation markers in either configuration. The Evaluation page selects the newest complete run per question set. Its answered-only citation coverage excludes flagged abstentions: on the recorded hard run, 21/23 base answers and 12/13 adapter answers contain resolved citations. The all-output coverage in this report is 24/29 and 28/29 respectively; these denominators must not be mixed.

## 8. Conclusion

The project successfully integrated a trained QLoRA adapter and evaluated it against the base generator. Results are mixed rather than uniformly positive: the adapter improves resolved-citation coverage on hard questions but produces a lower operational grounded rate and substantially more flagged abstentions. The experiment therefore demonstrates the importance of evaluating fine-tuning against task-specific outcomes instead of assuming that reduced training loss or increased citation frequency implies better scientific question answering.
