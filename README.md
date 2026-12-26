# ContractIQ

Evidence-grounded question answering over legal contracts, built with
Retrieval-Augmented Generation (RAG). Upload contracts, ask questions in plain
English, and get answers with citations to the exact source passages.

> **Note:** ContractIQ is an educational document-intelligence project, not a
> legal-advice system. When the documents don't contain enough evidence, it says
> so instead of guessing.

## Status

| Milestone | Status |
|---|---|
| 1. Project setup and FastAPI skeleton | ✅ Done |
| 2. Document ingestion (PDF, DOCX, TXT) | ✅ Done |
| 3. Chunking and embeddings | ✅ Done |
| 4. Retrieval: BM25, semantic, hybrid, reranking | ✅ Done |
| 5. Grounded answer generation with citations | ⏳ Next |
| 6. Evaluation (Precision@K, Recall@K, MRR, faithfulness) | Planned |
| 7. Production: auth, prompt-injection safeguards, logging, Docker | Planned |
| 8. Streamlit interface and deployment | Planned |

**Dataset:** [CUAD](https://www.atticusprojectai.org/cuad), 510 commercial
contracts labeled by lawyers for 41 clause types.
An 8-document sample is included in [data/sample](data/sample/).

## Tech stack

Python 3.11 · FastAPI · Pydantic · pytest · sentence-transformers (local
`BAAI/bge-small-en-v1.5` embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2`
reranker) · Chroma · rank-bm25. Planned: LangSmith, Streamlit, Docker.

## Getting started (Windows / PowerShell)

```powershell
git clone https://github.com/KevinDamavarapu/contractiq.git
cd contractiq
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then edit .env with your own values
uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/health> or the interactive API docs at
<http://127.0.0.1:8000/docs>.

## Running tests

```powershell
pytest
```
## Retrieval results (M4)

95 questions from 7 CUAD sample contracts. Each query is the plain-language
"Details" text of a CUAD question; a chunk counts as relevant if it overlaps the
passage the lawyers marked. Retrieval is limited to the question's contract,
k = 5, chunks of 1000 characters with 100 overlap, CPU only.

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR | s/query |
|---|---|---|---|---|---|
| Semantic (bge-small) | 0.421 | 0.611 | 0.674 | 0.519 | 0.04 |
| BM25 | 0.368 | 0.611 | 0.663 | 0.481 | 0.002 |
| Hybrid (RRF, k = 60) | 0.411 | 0.600 | 0.726 | 0.524 | 0.04 |
| Hybrid + cross-encoder rerank | **0.453** | **0.705** | **0.779** | **0.580** | 0.86 |

Reproduce with `python -m experiments.m4_retrieval_comparison`.

**Takeaways**
- BM25 and semantic search are complementary: each finds about 10 answers the
  other misses, which is why fusing them raises Hit@5.
- RRF rewards chunks both retrievers agree on, so a correct chunk only one of
  them ranks first can lose rank 1 (hybrid Hit@1 is slightly below semantic).
  The reranker reads each candidate with the question and recovers it.
- Reranking costs ~20× the time per query (~0.9 s for 20 candidates on CPU),
  acceptable next to an LLM call. Hybrid + rerank is the default pipeline.

**Caveats**
- 7 contracts is small. A contract-level bootstrap puts the Hit@5 gain of
  hybrid + rerank over semantic at roughly +2 to +21 points; the gain of hybrid
  alone over semantic is not distinguishable from zero.
- 12 of 107 answered questions are left out because their answers are not
  found in the PDF-extracted text.
- Relevance by chunk overlap is a proxy; M6 adds more contracts and hand labels.

**Design decisions**
- Chunk size 1000 / overlap 100 was chosen on a proxy metric (share of CUAD
  clauses kept intact in one chunk); 500 / 50 is the alternative to re-test.
- bge-small over all-MiniLM-L6-v2: 512-token limit, so 1000-character chunks
  are not truncated. Its query prefix was only spot-checked.
- BM25 uses Lucene's always-positive IDF; rank-bm25's `BM25Okapi` gives 0 to a
  word found in exactly half the chunks.

## Limitations

- No OCR: scanned PDFs yield no text. DOCX headers, footers, footnotes, text
  boxes and nested tables are ignored.
- Re-indexing a document deletes then adds its chunks, which is not atomic.
- The BM25 index is an in-memory snapshot; it must be refreshed after indexing.
- Chunk IDs depend on chunk settings: delete a document's chunks before
  re-indexing it with different settings.

## Project structure

```
app/
├── main.py            # FastAPI app: assembles the routers
├── api/               # HTTP endpoints and request/response models
├── core/config.py     # Typed settings from environment variables / .env
├── ingestion/         # Loaders (PDF, DOCX, TXT), cleaning, chunking
├── embeddings/        # Local sentence-transformers embedder
├── storage/           # Chroma vector store
├── indexing.py        # Load → chunk → embed → store one document
├── retrieval/         # Semantic, BM25, hybrid (RRF) and reranking retrievers
└── evaluation/        # CUAD labelled queries and retrieval metrics
experiments/           # M3 chunking and M4 retrieval experiments
tests/                 # pytest suite
```