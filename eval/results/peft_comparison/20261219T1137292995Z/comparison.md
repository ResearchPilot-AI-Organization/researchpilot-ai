# PEFT comparison: run 20261219T1137292995Z

Base model `Qwen/Qwen2.5-3B-Instruct`, adapter `adapters\qwen2.5-3b-researchpilot`, 12 questions from `eval/baseline_questions.json`. Both models get exactly the same evidence for each question (traditional RAG prompt), so differences come from the adapter alone.

| Metric | Base Qwen2.5-3B | + QLoRA adapter | Change |
|---|---|---|---|
| Grounded answers (valid citation, not abstained) | 92% | 75% | -17 pp ✗ |
| Abstained (INSUFFICIENT_EVIDENCE) | 0% | 0% |  |
| Citations per answer | 1.92 | 1.33 | -0.59 ✗ |
| Distinct papers cited per answer | 1 | 0.92 | -0.08 ✗ |
| Invalid citation markers (total) | 0 | 0 |  |
| Answers with no citation and no abstention | 1 | 3 | +2 ✗ |
| Answer length (words) | 109.1 | 100.7 | -8.4 |
| Latency per answer (s) | 7.68 | 9.78 | +2.1 ✗ |
| Errors | 0 | 0 |  |

| id | question | base | adapter |
|---|---|---|---|
| llm-01 | How does LoRA reduce the number of trainable parameters when fine-tuni | 1 cit. | 1 cit. |
| llm-02 | What does QLoRA add on top of LoRA to make fine-tuning fit on a single | 2 cit. | 1 cit. |
| llm-03 | How does the position of relevant information in a long context affect | 4 cit. | 2 cit. |
| llm-04 | Why do calibrated language models necessarily hallucinate? | 2 cit. | 1 cit. |
| rag-01 | How does Self-RAG decide when to retrieve and how does it critique its | 2 cit. | 0 cit. |
| rag-02 | How does Corrective RAG handle retrieved documents that are irrelevant | 2 cit. | 0 cit. |
| rag-03 | What metrics does Ragas use to evaluate retrieval-augmented generation | 1 cit. | 3 cit. |
| rag-04 | How does Dense Passage Retrieval train its question and passage encode | 1 cit. | 2 cit. |
| agent-01 | How does ReAct interleave reasoning traces and actions, and why does t | 0 cit. | 0 cit. |
| agent-02 | How does Reflexion use verbal feedback to improve an agent across tria | 2 cit. | 1 cit. |
| agent-03 | How does ToolLLM collect data and train models to use thousands of rea | 3 cit. | 2 cit. |
| agent-04 | Can multi-agent debate make language models more robust to adversarial | 3 cit. | 3 cit. |

