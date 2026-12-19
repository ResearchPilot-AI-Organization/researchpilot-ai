# ResearchPilot AI — Comparative Evaluation of RAG Pipelines

## 1. Evaluation Objective

The objective of this evaluation is to investigate whether
agentic retrieval, answer verification, and iterative
self-correction improve the quality and reliability of
research-oriented question answering compared with
traditional Retrieval-Augmented Generation (RAG).

The evaluation considers answer quality, evidence support,
citation correctness, completeness, relevance, and
computational efficiency.

## 2. Experimental Setup

| Configuration | Value |
|---|---|
| Language model | Qwen/Qwen2.5-3B-Instruct |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Vector database | ChromaDB |
| Retrieved passages | Top-k = 5 |
| Evaluation questions | 12 |
| Compared pipelines | 3 |
| Total pipeline outputs | 36 |
| Maximum automated answer revisions | 2 |
| Hardware | Apple M5, 24 GB unified memory |
| Execution environment | Local Python 3.11 |

The evaluation questions cover three research domains:

- Large language models
- Retrieval-augmented generation
- AI agents and agentic systems

The same language model, research corpus, embedding model,
and evaluation questions were used across all three
configurations to maintain experimental consistency.

## 3. Compared Pipelines

### Pipeline A — Traditional RAG

The traditional RAG pipeline performs a single retrieval
operation, constructs an evidence-based prompt, and
generates a cited research answer.

### Pipeline B — Agentic RAG

The agentic RAG pipeline introduces a retrieval workflow
that evaluates retrieved evidence and conditionally
performs query refinement and additional retrieval.

### Pipeline C — Verified Agentic RAG

The verified agentic RAG pipeline extends the agentic
retrieval workflow with:

- Rule-based answer verification
- Citation validation
- LLM-based semantic verification
- Feedback-driven answer revision
- Bounded self-correction
- Conditional answer acceptance or withholding

Pipeline C receives the exact initial answer generated
by Pipeline B. This isolates the contribution of
verification and self-correction from differences in
initial answer generation.

## 4. Evaluation Methodology

A combined evaluation methodology was adopted, consisting
of three complementary components.

### 4.1 Structural Evaluation

Structural evaluation measures directly observable
properties of the generated responses:

- Response completion rate
- Citation coverage
- Invalid citation markers
- Execution errors
- Response latency
- Number of automated answer revisions
- Answer abstention rate

Citation coverage is defined as the proportion of
answered questions containing at least one successfully
resolved citation.

Citation coverage does not establish that the cited
evidence supports every scientific claim.

### 4.2 LLM-Based Quality Evaluation

Qwen2.5-3B-Instruct was used to evaluate generated
responses against their corresponding questions,
retrieved evidence, and citations.

Four quality dimensions were assessed:

1. Faithfulness
2. Citation correctness
3. Completeness
4. Relevance

Each dimension was scored on a scale from 0 to 2.

| Score | Interpretation |
|---|---|
| 0 | Poor |
| 1 | Partial |
| 2 | Strong |

Faithfulness measures whether the scientific claims
are supported by retrieved evidence.

Citation correctness measures whether cited evidence
supports the associated claims.

Completeness measures whether the essential elements
required to answer the research question are included.

Relevance measures whether the response directly
addresses the research question without introducing
unnecessary or unrelated information.

These scores are ordinal quality assessments rather
than formally established claim-level accuracy
measurements.

### 4.3 External LLM-Based Evaluation

An external language model, ChatGPT, was used to
assess a targeted subset of generated responses.

The external evaluation examined faithfulness, citation
correctness, completeness, and relevance using the same
0–2 scoring rubric.

Three research questions were selected:

- LoRA and parameter-efficient fine-tuning
- Corrective Retrieval-Augmented Generation
- ReAct reasoning and action mechanisms

These questions produced nine pipeline outputs,
corresponding to five unique question-answer-evidence
combinations.

Identical combinations were evaluated only once to
maintain scoring consistency.

Pipeline identities and the original Qwen scores were
not included in the review prompts.

This assessment provides a cross-model comparison of
answer quality. However, it is not equivalent to
independent human expert evaluation.

## 5. Structural Evaluation Results

| Metric | Traditional RAG | Agentic RAG | Verified Agentic RAG |
|---|---:|---:|---:|
| Questions evaluated | 12 | 12 | 12 |
| Questions answered | 12 | 12 | 12 |
| Citation coverage (%) | 83.33 | 83.33 | 100.00 |
| Invalid citation markers | 0 | 0 | 0 |
| Mean latency (seconds) | 8.681 | 8.470 | 14.004 |
| Automated answer revisions | 0 | 0 | 3 |
| Abstained answers | 0 | 0 | 0 |
| Execution errors | 0 | 0 | 0 |

All three configurations successfully completed the
12-question evaluation without execution errors.

The verified agentic pipeline improved citation
coverage from 83.33% to 100%, representing an increase
of 16.67 percentage points.

Three automated answer revisions were performed
across two research questions.

This demonstrates that the verification mechanism
can identify structural issues and trigger corrective
generation when required.

## 6. LLM-Based Quality Evaluation Results

| Metric (/2) | Traditional RAG | Agentic RAG | Verified Agentic RAG |
|---|---:|---:|---:|
| Faithfulness | 1.917 | 1.917 | 1.917 |
| Citation correctness | 1.750 | 1.750 | 1.917 |
| Completeness | 1.750 | 1.750 | 1.750 |
| Relevance | 1.917 | 1.917 | 1.917 |
| Responses successfully evaluated | 12 | 12 | 12 |

The verified agentic pipeline achieved the highest
automated citation correctness score.

However, no improvements were observed in faithfulness,
completeness, or relevance according to the internal
LLM-based evaluator.

These findings indicate that the implemented verification
mechanism improved citation-related properties without
demonstrating improvements across every quality dimension.

## 7. External LLM-Based Evaluation Results

| Metric (/2) | Traditional RAG | Agentic RAG | Verified Agentic RAG |
|---|---:|---:|---:|
| Faithfulness | 1.667 | 1.667 | 1.667 |
| Citation correctness | 0.667 | 0.667 | 2.000 |
| Completeness | 1.000 | 1.000 | 1.667 |
| Relevance | 2.000 | 2.000 | 1.667 |
| Questions evaluated | 3 | 3 | 3 |

The external assessment identified improvements in
citation correctness and answer completeness following
verification and revision.

The faithfulness score remained unchanged.

A slight decrease in relevance was observed because
some revised responses introduced unnecessary
repetition and additional details.

The results suggest that verification and revision can
improve evidence presentation and answer completeness,
but may also introduce additional verbosity.

Because the subset was deliberately selected for
diagnostic analysis, these results should not be
generalised to the entire dataset.

## 8. Qualitative Analysis

### 8.1 LoRA

The generated answer identified trainable low-rank
matrices as the mechanism for reducing trainable
parameters.

However, it did not explicitly explain that pretrained
model weights remain frozen while smaller low-rank
update matrices are trained.

The verification mechanism accepted this incomplete
answer, demonstrating a limitation of the current
semantic verifier.

This case illustrates why valid citations alone cannot
establish answer completeness.

### 8.2 Corrective RAG

The initial answer explained document relevance
evaluation and query refinement but omitted citations
and external knowledge retrieval.

Following verification and revision, the answer included
supporting citations and described external knowledge
retrieval when the available context was insufficient.

The revised answer improved citation correctness and
completeness.

However, it continued to overstate the reliability of
corrective retrieval by implying that accurate information
could be guaranteed.

### 8.3 ReAct

The initial answer explained the benefits of combining
reasoning and actions but did not include citations or
explicitly describe the Thought-Action-Observation
sequence.

Following iterative revision, the answer incorporated
supporting citations, explained the interaction between
reasoning and acting, and discussed limitations related
to ineffective retrieval and reasoning errors.

Although completeness improved, the revised answer
contained unnecessary repetition.

## 9. Computational Efficiency

The mean response latency of each configuration was:

- Traditional RAG: 8.681 seconds
- Agentic RAG: 8.470 seconds
- Verified Agentic RAG: 14.004 seconds

Verification and self-correction increased average
response latency by approximately 5.53 seconds compared
with the agentic RAG pipeline.

This represents an approximately 65.3% increase in
average response latency under the tested conditions.

The additional computation results from semantic
verification and, when required, answer regeneration.

The observed trade-off highlights the importance of
conditional verification and bounded revision budgets.

Latency measurements represent a single experimental
run and may vary with model loading, resource usage,
retrieval complexity, and execution conditions.

## 10. Human-in-the-Loop Evaluation

A separate human-in-the-loop workflow was implemented
using LangGraph interruption and resumption mechanisms.

The workflow supports:

- Human approval
- Human rejection
- Feedback-driven answer revision
- Re-verification of revised answers
- Repeated human review
- Review history tracking
- Withholding answers that fail verification

Two independent revision budgets were established:

- Maximum automated revisions: 2
- Maximum human-requested revisions: 2

A real-model demonstration using Qwen successfully
executed the following sequence:

1. Research answer generation
2. Automated verification
3. Workflow interruption for human review
4. Human-requested changes
5. Answer revision and re-verification
6. Repeated workflow interruption
7. Final human approval

The demonstrated sequence completed with one
human-requested revision and zero automated answer
revisions.

Human intervention was evaluated separately and was
not included in the automated pipeline quality or
latency comparison.

## 11. Implementation Testing

Automated unit and integration tests were implemented
to validate the following components:

- Traditional RAG generation
- Evidence formatting and citation resolution
- Rule-based verification
- LLM-based semantic verification
- Hybrid verification
- Feedback-driven answer revision
- Automated revision limits
- Human approval and rejection
- LangGraph interruption and resumption
- Independent revision budgets
- Repeated human review
- Withholding unverified answers

Regression testing produced the following results:

| Test outcome | Count |
|---|---:|
| Passed | 66 |
| Failed | 0 |
| Skipped | 1 |

The skipped test corresponds to an optional
Hugging Face model integration test.

Real Qwen demonstrations were performed separately.

## 12. Evaluation Challenges and Limitations

### 12.1 Evaluator Output Reliability

The initial LLM-based evaluation produced seven JSON
parsing errors and suspiciously uniform quality scores.

The evaluation prompt was subsequently revised to remove
the all-zero example and unnecessary explanation field.

The revised prompt successfully evaluated all 36
responses without JSON parsing errors.

However, the substantial difference between the two
sets of automated scores demonstrates sensitivity to
evaluation prompt design.

Therefore, the resulting LLM-based scores should be
interpreted cautiously.

### 12.2 Evaluation Bias

The same Qwen model was used for answer generation,
semantic verification, and automated evaluation.

This may introduce self-evaluation bias.

The additional external LLM-based assessment provides
a separate model perspective but does not eliminate
all potential evaluation biases.

Independent human expert assessment remains desirable.

### 12.3 Evaluation Dataset Size

The primary evaluation consisted of 12 research
questions, with a targeted diagnostic subset of three
questions for external assessment.

These sample sizes limit the generalisability of
the observed results.

### 12.4 Retrieval Complexity

Traditional and agentic RAG generated identical
answers across all 12 evaluated questions.

This may indicate that the selected questions did not
sufficiently challenge the initial retrieval mechanism.

Additional analysis of retrieval traces and evaluation
using harder queries are required to isolate the
benefits of iterative retrieval refinement.

### 12.5 Verification Limitations

The semantic verifier did not consistently identify
incomplete explanations or unsupported certainty.

Successful verification should therefore not be
interpreted as a guarantee of factual correctness.

### 12.6 Checkpoint Persistence

The current human approval workflow uses an in-memory
LangGraph checkpointer.

Interrupted workflows can resume within the same
running application, but their state is not preserved
after the process terminates.

Persistent checkpoint storage may be considered in
future development.

## 13. Reproducibility

The evaluation can be reproduced using the following
scripts from the repository root with the required
Python environment, models, and vector index available.

### Comparative Pipeline Evaluation

    PYTHONPATH=src python scripts/compare_rag_pipelines.py

### Automated Quality Evaluation

    PYTHONPATH=src python scripts/evaluate_pipeline_quality.py <run_directory>

### External or Manual Review

    PYTHONPATH=src python scripts/human_evaluation.py

The human evaluation script currently references the
directory of the original completed comparison run.

The scripts generate structured JSON and JSONL files
containing responses, evidence, evaluation scores,
latency, and execution traces.

## 14. Conclusion

The evaluation demonstrates that integrating hybrid
verification and bounded self-correction into an
agentic RAG workflow can improve citation coverage
and citation correctness.

The external LLM-based assessment also identified
improvements in answer completeness for selected
diagnostic questions.

These improvements introduce additional computational
cost and may result in unnecessarily verbose responses.

Neither evaluation established an improvement in
faithfulness across the tested configurations.

The human-in-the-loop workflow introduces an additional
layer of oversight by allowing users to approve,
reject, and request revisions before releasing a
research answer.

Overall, the presented findings support the potential
value of verification and iterative correction in
research-oriented RAG systems, while highlighting
the need for larger evaluation datasets, harder retrieval
questions, and independent human expert assessment.
## 15. Extended Hard-Query Evaluation

An additional evaluation was conducted using 29 harder
research questions, including abbreviated, vague, and
keyword-based queries.

Across the three configurations, 87 pipeline outputs
were generated without execution errors.

| Metric | Traditional | Agentic | Verified |
|---|---:|---:|---:|
| Questions processed | 29 | 29 | 29 |
| Questions answered | 23 | 23 | 23 |
| Abstentions | 6 | 6 | 6 |
| Citation coverage (%) | 91.30 | 91.30 | 100.00 |
| Faithfulness (/2) | 2.000 | 2.000 | 1.957 |
| Citation correctness (/2) | 1.870 | 1.870 | 1.957 |
| Completeness (/2) | 1.870 | 1.870 | 1.826 |
| Relevance (/2) | 2.000 | 2.000 | 1.957 |
| Mean latency (s) | 7.937 | 7.783 | 15.562 |
| Answer revisions | 0 | 0 | 14 |
| Execution errors | 0 | 0 | 0 |

Citation coverage and quality scores were calculated
over the answered questions.

The agentic retrieval pipeline performed one retrieval
retry on the question "does RAG stop hallucinations".

The refined query incorporated retrieval-augmented
generation, factual grounding, and context faithfulness
as additional search terms.

The verified pipeline performed 14 automated answer
revisions and achieved complete citation coverage
among its answered questions.

However, verification did not improve every measured
quality dimension and introduced additional latency.

Across the standard and hard-query experiments, a
total of 41 questions and 123 pipeline outputs were
evaluated.

### 15.1 Recorded artifacts and outcome accounting

The standard and hard runs are tracked in `eval/results/pipeline_comparison/20261218T172319859226Z/` (36 records) and `eval/results/pipeline_comparison/20261218T190746622359Z/` (87 records). The verified pipeline returned 35 cited answers (12 standard and 23 hard) and withheld six hard-query answers: five were flagged as verification failures (one also flagged insufficient evidence), and one other was flagged insufficient evidence. These are distinct withheld outcomes, not six additional verification failures.

In the saved hard run, the question “does RAG stop hallucinations” underwent two answer revisions and the final verification flagged missing citations. An earlier live UI demonstration of an indirect answer is a separate observation, not the final saved verdict. Neither is evidence that parsing failed.

The hard-set citation coverage denominator is 23 answered questions, not 29 processed questions. Verification improved citation coverage and citation correctness but did not improve measured faithfulness. The base/adapter comparison in [the PEFT evaluation](peft_evaluation_report.md) instead reports citation coverage across all outputs, including refusals; do not compare these percentages as though the denominators were identical.
