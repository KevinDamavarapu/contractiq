"""Objects shared by the API endpoints."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, Security
from fastapi.security import APIKeyHeader

from app.core.config import get_settings
from app.embeddings.embedder import Embedder
from app.generation.llm import ClaudeClient
from app.generation.service import AnswerService
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.rerank import Reranker, RerankingRetriever
from app.retrieval.semantic import SemanticRetriever
from app.storage.user_store import User, UserStore
from app.storage.vector_store import VectorStore

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@lru_cache
def get_answer_service() -> AnswerService:
    """Build the pipeline on first use, then reuse it: loading the models takes seconds."""
    settings = get_settings()
    llm = ClaudeClient(settings)
    store = VectorStore(settings)
    semantic = SemanticRetriever(Embedder(settings), store)
    hybrid = HybridRetriever([semantic, BM25Retriever(store)])
    retriever = RerankingRetriever(hybrid, Reranker(settings), settings.rerank_candidates)
    return AnswerService(retriever, llm)


@lru_cache
def get_user_store() -> UserStore:
    """Open the user database once, then reuse it."""
    return UserStore(get_settings().users_db_path)


def get_current_user(
    key: Annotated[str | None, Security(api_key_header)],
    users: Annotated[UserStore, Depends(get_user_store)],
) -> User:
    """Return the user who sent the request, or stop it with a 401."""
    user = users.find_by_key(key) if key else None
    if user is None:
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")
    return user
