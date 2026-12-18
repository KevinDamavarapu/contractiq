from app.embeddings.embedder import Embedder
from app.retrieval.models import SearchResult
from app.storage.vector_store import VectorStore


class SemanticRetriever:
    """Dense retrieval: embed the question, return the nearest chunks."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def retrieve(self, query: str, k: int, doc_id: str | None = None) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query must not be empty")
        query_vector = self._embedder.embed_query(query)
        return self._store.search(query_vector, k=k, doc_id=doc_id)
