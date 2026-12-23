import math
import re

from rank_bm25 import BM25Okapi

from app.retrieval.models import SearchResult
from app.storage.vector_store import VectorStore

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, shared by indexing and querying so both match the same way."""
    return _TOKEN.findall(text.lower())


class _LuceneBM25(BM25Okapi):
    """BM25Okapi with Lucene's IDF, which is positive for every word.

    BM25Okapi's IDF is 0 for a word in exactly half the chunks and floors negative values
    to a small positive one, so a common word can outscore a rarer one.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, doc_freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - doc_freq + 0.5) / (doc_freq + 0.5))


class BM25Retriever:
    """Keyword retrieval: rank chunks by BM25 over the words they share with the query.

    The index is an in-memory snapshot of the store; call refresh() after indexing documents.
    """

    def __init__(self, store: VectorStore) -> None:
        self._store = store
        self.refresh()

    def refresh(self) -> None:
        self._chunks = self._store.get_chunks()
        # rank-bm25 divides by the number of chunks, so it cannot be built over none.
        corpus = [tokenize(chunk.text) for chunk in self._chunks]
        self._bm25 = _LuceneBM25(corpus) if corpus else None

    def retrieve(self, query: str, k: int, doc_id: str | None = None) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError("k must be at least 1")
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked = sorted(
            (
                (float(score), chunk)
                for score, chunk in zip(scores, self._chunks, strict=True)
                if score > 0 and (doc_id is None or chunk.doc_id == doc_id)
            ),
            key=lambda pair: pair[0],
            reverse=True,
        )
        return [chunk.model_copy(update={"score": score}) for score, chunk in ranked[:k]]
