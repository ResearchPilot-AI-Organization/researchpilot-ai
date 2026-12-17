# Traditional RAG vs agentic RAG

Baseline: `20261217T214216Z` (Qwen/Qwen2.5-3B-Instruct) · Agentic: `20261217T215733Z` (Qwen/Qwen2.5-3B-Instruct)

| Metric | Traditional (A) | Agentic | Δ |
|---|---|---|---|
| grounded_rate | 0.828 | 0.917 | +0.089 |
| insufficient_evidence_rate | 0.172 | 0.0 | -0.172 |
| mean_citations | 2.38 | 1.92 | -0.460 |
| mean_distinct_papers_cited | 1.79 | 1 | -0.790 |
| invalid_citation_markers | 0 | 0 | +0.000 |
| mean_latency_s | 9.51 | 12.68 | +3.170 |
| mean_retries | — | 0 | — |
| retrieval_insufficient_rate | — | 0.0 | — |
| mean_retrieval_ms | — | 874.9 | — |

| id | baseline grounded | agentic grounded | baseline papers | agentic papers | retries |
|---|---|---|---|---|---|
