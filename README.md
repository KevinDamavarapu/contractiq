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
| 5. Grounded answer generation with citations | ✅ Done |
| 6. Evaluation (Precision@K, Recall@K, MRR, faithfulness) | ✅ Done |
| 7. Production: auth, prompt-injection safeguards, logging, Docker | ✅ Done |
| 8. Streamlit interface and deployment | Planned |

**Dataset:** [CUAD](https://www.atticusprojectai.org/cuad), 510 commercial
contracts labeled by lawyers for 41 clause types.
An 8-document sample is included in [data/sample](data/sample/).

## Tech stack

Python 3.11 · FastAPI · Pydantic · pytest · sentence-transformers (local
`BAAI/bge-small-en-v1.5` embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2`
reranker) · Chroma · SQLite · rank-bm25 · Claude API · Docker. Planned: Streamlit.

## Getting started (Windows / PowerShell)

```powershell
git clone https://github.com/KevinDamavarapu/contractiq.git
cd contractiq
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env   # then edit .env with your own values
uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/health> or the interactive API docs at
<http://127.0.0.1:8000/docs>.

## Running tests

```powershell
pytest
```

## Asking questions (M5)

Set `LLM_API_KEY` in `.env` to a Claude API key, then ask about a sample contract
(it is indexed on first use):

```powershell
python -m experiments.m5_ask "Which state's law governs this agreement?"
```

The API offers the same pipeline as `POST /ask` for contracts in its own index. It
needs an API key and access to the contract (see [Production features](#production-features-m7)).

**How an answer is built**
1. Hybrid search + reranking picks 5 passages.
2. Claude answers from those passages only, as separate statements. Each one
   cites a passage number and an exact quote.
3. Code looks for every quote in the passage it cites. Statements without a
   verified quote are removed.
4. If the passages don't contain the answer, or nothing survives the check, the
   result is "insufficient evidence".

**Design decisions**
- Structured output instead of Claude's built-in citations: the API doesn't allow
  both in one request, and an explicit `sufficient_evidence` field makes refusals
  easy to measure.
- The LLM sits behind a small `LLMClient` interface, so a local model can be
  compared later.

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
- Relevance by chunk overlap is a proxy for finding the full answer.

**Design decisions**
- Chunk size 1000 / overlap 100 was chosen on a proxy metric (share of CUAD
  clauses kept intact in one chunk); 500 / 50 was re-tested and
  scored lower (Hit@5 0.695 vs 0.779, though 5 smaller chunks also hold less text).
- bge-small over all-MiniLM-L6-v2: 512-token limit, so 1000-character chunks
  are not truncated. Its query prefix was only spot-checked.
- BM25 uses Lucene's always-positive IDF; rank-bm25's `BM25Okapi` gives 0 to a
  word found in exactly half the chunks.

## Answer evaluation (M6)

280 CUAD questions on 7 contracts: 106 the lawyers answered and 174 they left
unlabelled. Answers by Claude Opus 5.6 from 5 passages (hybrid + rerank).

| Labelled questions (106) | |
|---|---|
| Fully correct | 79 (75%) |
| Partly correct | 9 (8%) |
| Wrong or missing the labelled answer | 4 (4%) |
| Refused | 14 (13%) |

| Unlabelled questions (174) | |
|---|---|
| Refused | 133 (76%) |
| Answered: clause exists but has no CUAD label | 16 (9%) |
| Answered: a "no" backed by the contract | 15 (9%) |
| Answered: overreach (evidence doesn't fit the question) | 7 (4%) |
| Answered: unsure | 3 (2%) |

Faithfulness: 449 of 453 statements (99%) are supported by the passages.

**Takeaways**
- Retrieval is the main weakness: a labelled passage was missing in 10 of the 14
  refusals and 11 of the 13 partial or wrong answers.
- Going from 5 to 10 passages would raise the questions with every labelled chunk
  retrieved from 62 to 74 of 94. Its effect on the answers is not tested yet.
- Faithful is not the same as relevant: the judge flagged only 1 of the 7
  overreach answers, because their statements are true but off the question.

**How it was graded**
- Correctness and faithfulness: Claude Sonnet 5.6 as judge. All 13 low grades and
  a random 12 of the 79 "full" grades were then reviewed by Claude; the judge was
  sometimes too lenient and sometimes too strict.
- Unlabelled answers: verdicts by Claude, listed in
  [data/eval](data/eval/m6_unlabelled_answers.csv). No human or lawyer has checked
  them, and Claude graded Claude, so treat these numbers as estimates.
- One run on 7 contracts. API cost: $4.85 for answers, $1.26 for the judge.

Reproduce with `python -m experiments.m6_run`, then `m6_refusals` and `m6_judge`.

## Production features (M7)

- **API keys:** `/ask` needs an `X-API-Key` header. Only a SHA-256 hash of each
  key is stored.
- **Document access:** users can query only contracts granted to them. Any other
  contract gives the same 404 as one that doesn't exist, so nobody can find out
  which contracts are indexed.
- **Prompt injection:** contract text can't close its passage or fake a question
  tag. In 12 test runs with hidden instructions (4 attacks, 3 runs each), Claude
  followed none of them. Reproduce with `python -m experiments.m7_injection`.
- **Logging:** one request ID links the user, retrieval time, Claude time and
  token usage. Questions, contract text and API keys are not logged.
- **Docker:** the image runs as a non-root user and contains no secrets or data.

Add a user and give them access to an indexed contract:

```powershell
python -m app.auth.create_user NAME
python -m app.auth.grant_access NAME DOC_ID
```

### Run with Docker

```powershell
docker compose up -d --wait   # the first start downloads the models
docker compose exec api python -m app.auth.create_user NAME
docker compose down
```

Data is kept in `docker_data/`, separate from a run without Docker.

## Limitations

- No OCR: scanned PDFs yield no text. DOCX headers, footers, footnotes, text
  boxes and nested tables are ignored.
- Re-indexing a document deletes then adds its chunks, which is not atomic.
- The BM25 index is an in-memory snapshot; it must be refreshed after indexing.
- Chunk IDs depend on chunk settings: delete a document's chunks before
  re-indexing it with different settings.
- A verified citation proves that the quote is in the cited passage, not that it
  answers the question (see the overreach results in M6).
- Removing an unverified statement can leave a later one that depends on it.
- Quotes must match apart from case and whitespace, so a real quote with altered
  punctuation is rejected.
- There is no upload endpoint yet: `/ask` only sees contracts indexed from Python.
- Retrieved passages are sent to the Claude API, so don't index contracts you
  aren't allowed to share with it.
- Prompt injection was tested with one question and four simple attacks only. A
  false claim that quotes the attacker's own sentence passes the citation check.
- There is no rate limit, and no command yet to replace or revoke an API key.

## Project structure

```
app/
├── main.py            # FastAPI app: assembles the routers
├── api/               # HTTP endpoints and request/response models
├── core/config.py     # Typed settings from environment variables / .env
├── core/log_setup.py  # Log format with a request ID on every line
├── auth/              # API keys, and commands to add users and grant access
├── ingestion/         # Loaders (PDF, DOCX, TXT), cleaning, chunking
├── embeddings/        # Local sentence-transformers embedder
├── storage/           # Chroma vector store; SQLite users and document access
├── indexing.py        # Load → chunk → embed → store one document
├── retrieval/         # Semantic, BM25, hybrid (RRF) and reranking retrievers
├── generation/        # Prompt, Claude client, citation check, answer service
├── text_spans.py      # Finds a quote in a text, ignoring case and whitespace
└── evaluation/        # CUAD labelled queries and retrieval metrics
experiments/           # Scripts behind the M3-M6 results
tests/                 # pytest suite
```
