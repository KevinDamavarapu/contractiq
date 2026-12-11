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
| 2. Document ingestion (PDF, DOCX, TXT) | ⏳ Next |
| 3. Chunking and embeddings | Planned |
| 4. Retrieval: BM25, semantic, hybrid, reranking | Planned |
| 5. Grounded answer generation with citations | Planned |
| 6. Evaluation (Precision@K, Recall@K, MRR, faithfulness) | Planned |
| 7. Production: auth, prompt-injection safeguards, logging, Docker | Planned |
| 8. Streamlit interface and deployment | Planned |

**Dataset:** [CUAD](https://www.atticusprojectai.org/cuad), 510 commercial
contracts labeled by lawyers for 41 clause types.
An 8-document sample is included in [data/sample](data/sample/).

## Tech stack

Python 3.11 · FastAPI · Pydantic · pytest. Planned: LangChain, Chroma, BM25,
cross-encoder reranking, LangSmith, Streamlit, Docker.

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

## Project structure

```
app/
├── main.py            # FastAPI app: assembles the routers
├── api/
│   ├── routes/        # HTTP endpoints
│   └── schemas/       # Request/response models (Pydantic)
└── core/
    └── config.py      # Typed settings from environment variables / .env
tests/                 # pytest suite
```