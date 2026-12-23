from app.retrieval.models import Retriever, SearchResult


class HybridRetriever:
    """Fuse several retrievers' rankings with Reciprocal Rank Fusion (RRF).

    A chunk scores sum(1 / (rrf_k + rank)) over the lists it appears in, rank counted from 1.
    Only ranks are used, so retrievers with scores on different scales can be combined.
    """

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, candidates: int = 20) -> None:
        if not retrievers:
            raise ValueError("need at least one retriever")
        if rrf_k < 0:
            raise ValueError("rrf_k must not be negative")
        if candidates < 1:
            raise ValueError("candidates must be at least 1")
        self._retrievers = retrievers
        self._rrf_k = rrf_k
        self._candidates = candidates

    def retrieve(self, query: str, k: int, doc_id: str | None = None) -> list[SearchResult]:
        if k < 1:
            raise ValueError("k must be at least 1")
        depth = max(k, self._candidates)

        fused: dict[str, float] = {}
        first_seen: dict[str, SearchResult] = {}
        for retriever in self._retrievers:
            for rank, result in enumerate(retriever.retrieve(query, depth, doc_id), start=1):
                fused[result.chunk_id] = fused.get(result.chunk_id, 0.0) + 1.0 / (
                    self._rrf_k + rank
                )
                first_seen.setdefault(result.chunk_id, result)

        ranked = sorted(fused, key=fused.__getitem__, reverse=True)
        return [first_seen[cid].model_copy(update={"score": fused[cid]}) for cid in ranked[:k]]
