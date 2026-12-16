from sentence_transformers import SentenceTransformer

from app.core.config import Settings


class Embedder:
    """Turns text into vectors with a local sentence-transformers model."""

    def __init__(self, settings: Settings) -> None:
        self._model = SentenceTransformer(
            settings.embedding_model_name,
            device=settings.embedding_device,
        )
        self._batch_size = settings.embedding_batch_size
        self._query_prefix = settings.embedding_query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages for indexing.

        Returns one vector per text, in the same order as texts.
        """
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query, adding the model's query prefix."""
        vector = self._model.encode(
            self._query_prefix + query,
            normalize_embeddings=True,
        )
        return vector.tolist()
