## Research Knowledge Base

ResearchPilot AI uses a curated scientific research corpus covering Large Language Models (LLMs), Agentic AI, and Retrieval-Augmented Generation (RAG).

### Dataset Statistics

| Metric | Value |
|---|---:|
| Research papers | 162 |
| Research domains | 3 |
| Research subtopics | 15 |
| Foundational papers | 12 |
| Extracted pages | 3,271 |
| Original chunks | 15,504 |
| Final retrieval chunks | 15,495 |
| Excluded chunks | 9 |
| Data retention | 99.942% |

### Data Processing Pipeline

1. Automated research paper collection using the arXiv API.
2. Duplicate paper detection and metadata preservation.
3. PDF text extraction using PyPDF.
4. Text cleaning and Unicode error handling.
5. Recursive text chunking using LangChain.
6. Automated dataset validation.
7. Data quality analysis and filtering.
8. Export of the final retrieval dataset.

### Chunking Configuration

- Method: RecursiveCharacterTextSplitter
- Chunk size: 1,000 characters
- Target overlap: 200 characters
- Average final chunk length: 886.26 characters

### Final Retrieval Dataset

The `data/processed/retrieval_chunks.json` file contains the processed text and source metadata required for embedding generation, semantic search, and evidence-grounded response generation.

The original dataset remains preserved under `data/versions/v1.0` for comparative experiments.

### Limitations

PDF extraction may imperfectly represent mathematical equations, figures, and complex tables. Paper relevance and redistribution licenses require review. Retrieval effectiveness will be measured during subsequent development phases.