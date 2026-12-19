# ResearchPilot — Retrieval Evaluation Report

_Generated 2026-12-18T22:49:02 · Member 2 (Retrieval & Agentic Workflow)_

## 1. Summary

On the **gold** set (29 queries), single-shot semantic search reaches **Recall@5 = 0.520**, **Precision@5 = 0.538** and **MRR = 0.726** (Hit@5 = 0.966). The agentic retrieval loop (assessment → conditional rewrite → bounded retry) reaches Recall@5 = 0.520, Precision@5 = 0.538 and MRR = 0.726. Median end-to-end latency of the loop is 17.84 ms (p95 23.61 ms).

On the **hard** set (29 vague or abbreviated rewordings of the gold questions, same relevance labels), single-shot Recall@5 is 0.173; the selected configuration ties single-shot search (Recall@5 = 0.173, MRR = 0.366). Enabling retry on partial increases recall slightly in the separate ablation, with mixed MRR results; the final configuration keeps it disabled (see [evaluation summary](EVALUATION_SUMMARY.md)).

## 2. Final retrieval configuration

Source: `configs/retrieval.json`

| Setting | Value |
|---|---|
| `embedding_model` | `BAAI/bge-small-en-v1.5` |
| `embed_with_title` | `False` |
| `collection_name` | `exp_bge-small-en-v1-5__notitle` |
| `default_top_k` | `5` |
| `max_retries` | `2` |
| `sufficient_score` | `0.8` |
| `partial_score` | `0.7` |
| `min_term_coverage` | `0.5` |
| `retry_on_partial` | `False` |
| `insufficient_policy` | `abstain` |
| `query_transformer` | `researchpilot.graph.query_transform:transform_query` |
| `generator` | `None` |

## 3. Corpus

15,495 chunks from 162 papers · chunks per domain: {'RAG': 4348, 'LLM': 5428, 'Agentic AI': 5719} · fingerprint `5c1936d789c2a187`


## 4. Retrieval effectiveness

| Eval set | Method | Queries | Recall@5 | Precision@5 | MRR@10 | Hit@5 |
|---|---|---|---|---|---|---|
| gold | single-shot | 29 | 0.520 | 0.538 | 0.726 | 0.966 |
| gold | agentic loop (Member 1 transform) | 29 | 0.520 | 0.538 | 0.726 | 0.966 |
| gold | agentic loop (rule-based rewrite) | 29 | 0.520 | 0.538 | 0.726 | 0.966 |
| hard | single-shot | 29 | 0.173 | 0.200 | 0.366 | 0.517 |
| hard | agentic loop (Member 1 transform) | 29 | 0.173 | 0.200 | 0.366 | 0.517 |
| hard | agentic loop (rule-based rewrite) | 29 | 0.173 | 0.200 | 0.366 | 0.517 |
| smoke_known_item | single-shot | 142 | 0.634 | 0.127 | 0.535 | 0.634 |
| smoke_known_item | agentic loop (Member 1 transform) | 142 | 0.634 | 0.127 | 0.534 | 0.634 |
| smoke_known_item | agentic loop (rule-based rewrite) | 142 | 0.634 | 0.127 | 0.535 | 0.634 |

**Per domain (gold, single-shot):**

| Domain | Queries | Recall@5 | Precision@5 | MRR | Hit@5 |
|---|---|---|---|---|---|
| Agentic AI | 10 | 0.498 | 0.600 | 0.858 | 1.000 |
| LLM | 9 | 0.609 | 0.378 | 0.596 | 1.000 |
| RAG | 10 | 0.463 | 0.620 | 0.711 | 0.900 |

## 5. Agentic workflow behaviour

- Accepted on the first attempt (no rewrite needed): **98%** of queries (retry_on_partial=`False`)
- Mean retries per query: **0.02** (distribution {0: 49, 1: 1})
- Final evidence status: {'sufficient': 27, 'partial': 23}
- Insufficient-evidence rate: **0%** (policy: `abstain`)
- Errors raised inside the loop: 0

On the hard set the loop rewrote more often: accepted on the first attempt for **97%**, mean retries **0.034**, evidence status {'partial': 18, 'sufficient': 11}.

## 6. Response times

| Measurement | p50 (ms) | p95 (ms) | mean (ms) |
|---|---|---|---|
| Semantic search (embed + vector search) | 16.96 | 22.4 | 16.55 |
| Agentic loop, end to end | 17.84 | 23.61 | 18.54 |

Batch throughput: 819.9 queries/s.  
Mean time per node: `retrieve` 16.92 ms, `evaluate_retrieval` 0.05 ms, `finalize_retrieval` 0.07 ms, `rewrite_query` 0.06 ms

## 8. Method and limitations

- **Metrics** are macro-averaged over queries. Recall@5 = share of relevant items in the top 5; Precision@5 = relevant results in the top 5 ÷ 5; MRR = 1 / rank of the first relevant result (depth 10).
- **Smoke known-item** queries are sentences copied from random chunks. They test the pipeline, not answer quality, and generic academic sentences make them pessimistic.
- **Hard** queries are vague, abbreviated or keyword-only rewordings of the gold questions and reuse their relevance labels, to test whether query rewriting recovers relevant passages.
- **Gold** relevance labels were LLM-assisted and spot-checked by the author. They were pooled from the system's own top-10 results (global and domain-filtered), which can favour the configuration used for labelling.
- **Assessment thresholds** are heuristic (top-1 cosine + keyword coverage), calibrated on the primary set.
- **Latency** was measured on the machine that generated this report; GPU vs CPU changes it substantially.
