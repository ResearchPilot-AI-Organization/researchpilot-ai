# Corpus ingestion and query transformation (Member 1)

**Scope:** how the 162-paper corpus was built (`src/researchpilot/ingestion/`), how query transformation works (`src/researchpilot/graph/query_transform.py`), and how both connect to retrieval (Member 2) and generation (Member 3).

## 1. Corpus at a glance

| Item | Value |
|---|---|
| Papers | 162 (LLM 56 · RAG 54 · Agentic AI 52) |
| Subtopics | 15 (5 per domain), plus 12 foundational papers |
| Extracted pages | 3,271 |
| Chunks after splitting | 15,504 |
| Final retrieval chunks | **15,495**: 9 excluded, 99.942% retained |
| Average chunk length | 886.26 characters (the maximum is 1,000) |
| Output | `data/processed/retrieval_chunks.json` (not in git; see §5) |

Statistics files are in `docs/corpus_statistics.json`, `docs/corpus_manifest.json` and `docs/final_quality_report.json`.

## 2. Pipeline

Run from the repo root in this order. Every script reads and writes under `data/`.

| # | Script | Input → output | What it does |
|---|---|---|---|
| 1 | `ingestion/expand_corpus.py` | arXiv → `data/raw/*.pdf`, `data/raw/metadata.json` | Runs one arXiv query per subtopic (the `TOPICS` dict; 10 papers per subtopic). Removes duplicates by version-less arXiv ID (`canonical_id`). Metadata is written atomically (`.tmp` then replace). |
| 2 | `ingestion/add_foundational_papers.py` | arXiv IDs → raw PDFs + metadata | Backs up the baseline to `data/versions/v1.0` first, then adds 12 foundational papers (Transformer, GPT-3, InstructGPT, LoRA, QLoRA, Lost in the Middle, ReAct, Reflexion, RAG, DPR, Self-RAG, CRAG) with their domain and subtopic. |
| 3 | `ingestion/pdf_parser.py` | PDFs → `data/processed/documents.json` | Extracts text page by page with PyPDF. `clean_text` replaces invalid surrogates with U+FFFD, removes NUL bytes, and collapses extra spaces and blank lines. Produces one LangChain `Document` per page (metadata listed below). |
| 4 | `ingestion/chunking.py` | `documents.json` → `chunks.json` | `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""], add_start_index=True)`. Chunk IDs are `"{paper_id}_p{page}_c{n}"`, which are stable for a given PDF and page. |
| 5 | `ingestion/quality_check.py` | `chunks.json` → `data/processed/quality_review/` | Writes review files: `short_chunks.csv` (under 100 characters), `unicode_issues.csv`, `paper_review.csv` and `quality_report.json`. |
| 6 | `ingestion/finalize_corpus.py` | `chunks.json` → **`retrieval_chunks.json`** | Excludes chunks that contain only a page number (and nothing else) or more than 9 U+FFFD characters. Keeps chunks with 1–9 such characters but flags them (`unicode_issue`, `replacement_count`). It **asserts** that no paper lost all its chunks, chunk IDs are unique, counts reconcile, and every chunk length is between 1 and 1,000. Writes `excluded_chunks.json` and `final_quality_report.json`. `chunks.json` is preserved. |
| 7 | `ingestion/corpus_stats.py` | raw + processed → `corpus_statistics.json` | Counts papers, pages and chunks per topic, and chunk-length statistics. |

`ingestion/arxiv_client.py` provides `download_pdf`, which verifies TLS with certifi, sets a 60-second timeout and a User-Agent, and rejects any download that doesn't start with `%PDF-`. It also has `collect_papers`, the original 5-paper RAG query.

**Chunk record** (`retrieval_chunks.json`, LangChain format):
```json
{"page_content": "...",
 "metadata": {"chunk_id": "2310.11511v1_p4_c2", "paper_id": "2310.11511v1", "title": "...",
              "topic": "RAG", "subtopic": "Advanced RAG", "authors": ["..."], "published": "...",
              "source_url": "http://arxiv.org/abs/2310.11511v1", "pdf_url": "...", "pdf_file": "...",
              "page": 4, "total_pages": 30, "start_index": 812, "chunk_number": 2, "chunk_length": 997,
              "unicode_issue": false, "replacement_count": 0}}
```

**Contract with retrieval (Member 2):** the loader flattens `metadata` and maps `page_content` → `text`, `page` → `page_start`/`page_end`, and `topic` → `domain`. `validate` checks for exactly 15,495 chunks, 162 papers, the three domains, unique IDs and page metadata. All other metadata fields (subtopic, authors, `source_url`, …) are kept on every retrieved passage. If you change field names or counts, update `configs/retrieval.json` (`field_map`, expected counts) and rebuild the index.

## 3. Query transformation

`transform_query(question: str, previous_query: str, feedback: str) -> str` is called by the retrieval loop's `rewrite_query` node when the evidence is insufficient (and when it is partial, if `retry_on_partial=true`). It is switched on in `configs/retrieval.json`:
```json
"query_transformer": "researchpilot.graph.query_transform:transform_query"
```
The environment variable `RP_QUERY_TRANSFORMER=researchpilot.graph.query_transform:transform_query` does the same.

**How it works.** It is deterministic and uses no LLM:
1. **Expands known abbreviations** with the `_EXPANSIONS` table: Self-RAG, CRAG, GraphRAG, QLoRA, LoRA, PEFT, RAG, LLM(s), DPR, RLHF and ReAct. Matching is whole-token, so "RAG" inside "Self-RAG" isn't expanded twice, and an expansion is skipped if its text is already in the question.
2. **Brings back missing terms.** It reads `missing terms: …` from Member 2's feedback (for example `top1=0.512 mean@3=0.498 coverage=40%; missing terms: self-rag, critique`), keeps only the terms that actually occur in the original question (at most 8), and puts them first.
3. **Adds topical synonyms** only when the wording supports them: questions mentioning hallucination get "factual grounding" and "context faithfulness"; questions asking to compare or contrast (vs, versus, difference) get "comparative evaluation".
4. **Returns the first candidate** that differs from both the previous query and the original question, in this order:
   - `{missing} {question} {expansions}`
   - `{question} {expansions}`
   - `… research evidence`
   - `… methods and evaluation`

   If no candidate is distinct, it raises `RuntimeError`.

**Failure handling:** errors, empty results or repeated queries never stop the graph. Member 2's loop records the error in `state["errors"]` and falls back to its rule-based rewrite. If the module can't be imported at all (for example, on a branch without it), the loop logs a warning and uses the rule-based rewrite.

**Optional LLM rewriting:** `make_llm_transformer(chat_model)` returns a callable with the same signature. It computes the deterministic query first and sends it to the LLM as a candidate. The question is passed as JSON data, never as instructions. The LLM's output is accepted only if it is a single line of at most 1,000 characters that differs from the question and the previous query; otherwise the deterministic query is used.

**Shared state:** `contracts.ResearchState` extends Member 2's `RetrievalState` with `route` (`research`, `general`, `ambiguous` or `out_of_scope`), `clarification_question` and `answer`. Retrieval fields and their reducers (`query_history`, `attempts`, `grade_history`, `timings`, `errors`) are inherited unchanged.

## 4. Tests

| File | Covers | Needs `data/`? |
|---|---|---|
| `tests/test_query_transform.py` | Expansion and focus terms, comparisons, QLoRA, distinct second query, ignoring unrelated feedback, blank question, LLM adapter and its fallback | no |
| `tests/test_query_retrieval_integration.py` | `ResearchState` keeps retrieval fields and reducers; the transformer runs inside a parent graph | no |
| `tests/test_ingestion.py` | Paper coverage, no empty chunks, chunk size, unique IDs, metadata, original page content | **yes** |
| `tests/test_corpus.py` | Totals, topic and subtopic distribution, duplicates, PDFs, chunk and page coverage, foundational papers | **yes** |

```bat
set PYTHONPATH=src
pytest tests/test_query_transform.py tests/test_query_retrieval_integration.py -q
pytest tests/test_ingestion.py tests/test_corpus.py -q
```
The first command runs anywhere. The second needs `data/raw` and `data/processed`, so run it on a machine with the corpus. In CI and in fresh clones it errors with `FileNotFoundError`, which is expected.

## 5. Data that isn't in git

`data/` (PDFs, `documents.json`, `chunks.json`, `retrieval_chunks.json`) is excluded from git. To set up a new machine:
- copy `data/processed/retrieval_chunks.json` from a teammate, then run `python -m researchpilot.retrieval index` (about 2 minutes), **or**
- unzip the index package from `python scripts/export_index.py`. That's enough for search, but not for re-running ingestion.

Re-running steps 1–2 downloads from arXiv and can give a different corpus if arXiv search results have changed. For comparable experiments, keep the `data/versions/v1.0` baseline.

## 6. Known limitations

- PDF extraction can mangle equations, tables and figure text, and two-column layouts can interleave text. Affected chunks are flagged by `unicode_issue` and listed in `quality_review/`.
- Chunks overlap by 200 characters, so a sentence can appear in two neighbouring chunks. Evaluation treats only the labelled chunk as correct, which slightly understates chunk-level scores.
- Paper licences for redistribution still need review before the corpus is shared outside the team.
- Query transformation only helps when the loop actually retries. The current grader rates most vague questions as "partial", so on the hard set the loop rarely retried. See `eval/results/EVALUATION_SUMMARY.md` for the `retry_on_partial` comparison.
