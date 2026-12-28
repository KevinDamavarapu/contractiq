"""Objects shared by the API endpoints."""

from functools import lru_cache

from app.core.config import get_settings
from app.embeddings.embedder import Embedder
from app.generation.llm import ClaudeClient
from app.generation.service import AnswerService
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.rerank import Reranker, RerankingRetriever
from app.retrieval.semantic import SemanticRetriever
from app.storage.vector_store import VectorStore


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
