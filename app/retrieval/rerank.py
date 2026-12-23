from sentence_transformers import CrossEncoder

from app.core.config import Settings
from app.retrieval.models import Retriever, SearchResult


class Reranker:
    """Re-scores retrieved chunks by reading each one together with the query (cross-encoder).

    Scores are the model's raw logits: higher is more relevant, but they are unbounded and
    often negative, so compare them only within one query.
    """

    def __init__(self, settings: Settings) -> None:
        self._model = CrossEncoder(settings.reranker_model_name, device=settings.embedding_device)

    def rerank(self, query: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        """The k most relevant of results, best first, with the cross-encoder's score."""
        if k < 1:
            raise ValueError("k must be at least 1")
        if not results:
            return []
        scores = self._model.predict([(query, result.text) for result in results])
        ranked = sorted(zip(scores, results, strict=True), key=lambda pair: pair[0], reverse=True)
        return [result.model_copy(update={"score": float(score)}) for score, result in ranked[:k]]


class RerankingRetriever:
    """Two-stage retrieval: a fast first stage finds candidates, the reranker orders them.

    The first stage only has to get the right chunk somewhere into the candidates; the
    cross-encoder, too slow to run over every chunk, then picks the best k of those.
    """

    def __init__(self, first_stage: Retriever, reranker: Reranker, candidates: int = 20) -> None:
        if candidates < 1:
            raise ValueError("candidates must be at least 1")
        self._first_stage = first_stage
        self._reranker = reranker
        self._candidates = candidates

    def retrieve(self, query: str, k: int, doc_id: str | None = None) -> list[SearchResult]:
        if k < 1:
            raise ValueError("k must be at least 1")
        candidates = self._first_stage.retrieve(query, max(k, self._candidates), doc_id)
        return self._reranker.rerank(query, candidates, k)
