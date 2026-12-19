# ResearchPilot — Member 2 evaluation summary

_Run 20261218T204832Z · embedding `BAAI/bge-small-en-v1.5` · LLM `Qwen/Qwen2.5-3B-Instruct` · query transformer `researchpilot.graph.query_transform:transform_query`_

## Retrieval

| Set | Method | retry_on_partial | Recall@5 | Precision@5 | MRR | Hit@5 |
|---|---|---|---|---|---|---|
| gold | single-shot | False | 0.520 | 0.538 | 0.726 | 0.966 |
| gold | agentic loop (Member 1 transform) | False | 0.520 | 0.538 | 0.726 | 0.966 |
| gold | agentic loop (rule-based rewrite) | False | 0.520 | 0.538 | 0.726 | 0.966 |
| hard | single-shot | False | 0.173 | 0.200 | 0.366 | 0.517 |
| hard | agentic loop (Member 1 transform) | False | 0.173 | 0.200 | 0.366 | 0.517 |
| hard | agentic loop (rule-based rewrite) | False | 0.173 | 0.200 | 0.366 | 0.517 |
| gold | agentic loop (Member 1 transform) | True | 0.535 | 0.552 | 0.714 | 1.000 |
| gold | agentic loop (rule-based rewrite) | True | 0.475 | 0.517 | 0.695 | 0.931 |
| hard | agentic loop (Member 1 transform) | True | 0.179 | 0.207 | 0.361 | 0.552 |
| hard | agentic loop (rule-based rewrite) | True | 0.181 | 0.214 | 0.366 | 0.552 |

**retry_on_partial:** keep false; small observed recall gains with the Member 1 transformer were accompanied by lower MRR, and no statistically established improvement was demonstrated (hard Recall@5 0.173->0.179, MRR 0.366->0.361; gold Recall@5 0.520->0.535, MRR 0.726->0.714).

Configured loop on the hard set: accepted first time 97%, mean retries 0.034, evidence {'partial': 18, 'sufficient': 11}.

## Generation (traditional vs agentic, same questions)

| Questions | Pipeline | n | Grounded | Abstained | Citations | Papers cited | Invalid markers | Latency s | Mean retries |
|---|---|---|---|---|---|---|---|---|---|
| baseline | traditional | 12 | 0.917 | 0.000 | 1.920 | 1 | 0 | 11.680 | — |
| baseline | agentic | 12 | 0.917 | 0.000 | 1.920 | 1 | 0 | 12.300 | 0 |
| hard | traditional | 29 | 0.828 | 0.172 | 2.380 | 1.790 | 0 | 12.330 | — |
| hard | agentic | 29 | 0.828 | 0.172 | 2.280 | 1.690 | 0 | 12.240 | 0.034 |

Per-question tables: `comparison.md` in each `eval/results/agentic_rag/<run>/` folder.

## Verification

- [x] retrieval report headline uses the labelled gold set
- [x] retrieval report includes the hard set
- [x] every eval set compares single-shot with the agentic loop
- [x] retry_on_partial report exists
- [x] baseline/agentic: traditional and agentic answered the same question ids (12)
- [x] baseline/agentic: all 12 questions answered
- [x] baseline/agentic: no errors
- [x] baseline/agentic: question file unchanged since the run
- [x] baseline/agentic: comparison.md has a row for every question
- [x] hard/agentic: traditional and agentic answered the same question ids (29)
- [x] hard/agentic: all 29 question IDs processed (including flagged abstentions)
- [x] hard/agentic: no errors
- [x] hard/agentic: question file unchanged since the run
- [x] hard/agentic: comparison.md has a row for every question

**ALL CHECKS PASSED**
