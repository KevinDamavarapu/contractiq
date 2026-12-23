import pytest

from app.core.config import Settings
from app.retrieval.models import SearchResult
from app.retrieval.rerank import Reranker, RerankingRetriever


def result(chunk_id: str, text: str = "some text") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id="doc-a",
        filename="a.pdf",
        text=text,
        score=0.0,
        start_char=0,
        end_char=len(text),
    )


@pytest.fixture(scope="module")
def reranker() -> Reranker:
    """Load the real cross-encoder once and share it across the tests that need it."""
    settings = Settings(
        reranker_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", embedding_device="cpu"
    )
    return Reranker(settings)


CLAUSES = [
    "Payment is due within 45 days of invoice.",
    "Either party may terminate this Agreement upon thirty days written notice.",
    "This Agreement is governed by the laws of the State of Delaware.",
]


def test_rerank_puts_answering_chunk_first_without_shared_words(reranker):
    candidates = [result(f"doc-a:{i}", text) for i, text in enumerate(CLAUSES)]

    results = reranker.rerank("Can the vendor end the contract early?", candidates, k=3)

    assert results[0].chunk_id == "doc-a:1"
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_rerank_returns_at_most_k(reranker):
    candidates = [result(f"doc-a:{i}", text) for i, text in enumerate(CLAUSES)]

    assert len(reranker.rerank("termination", candidates, k=2)) == 2


def test_rerank_with_no_candidates_returns_empty_list(reranker):
    assert reranker.rerank("termination", [], k=3) == []


def test_rerank_rejects_k_below_one(reranker):
    with pytest.raises(ValueError):
        reranker.rerank("termination", [result("doc-a:0")], k=0)


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, query, k, doc_id=None):
        self.calls.append((query, k, doc_id))
        return self.results[:k]


class FakeReranker:
    """Reverses the candidates, so tests can tell reranked output from first-stage output."""

    def __init__(self):
        self.calls = []

    def rerank(self, query, results, k):
        self.calls.append((query, [r.chunk_id for r in results], k))
        return list(reversed(results))[:k]


def test_retrieve_reranks_first_stage_candidates():
    first_stage = FakeRetriever([result("A"), result("B"), result("C")])
    reranker = FakeReranker()

    results = RerankingRetriever(first_stage, reranker, candidates=20).retrieve("q", k=2)

    assert reranker.calls == [("q", ["A", "B", "C"], 2)]
    assert [r.chunk_id for r in results] == ["C", "B"]


def test_retrieve_asks_first_stage_for_candidates_and_passes_doc_id():
    first_stage = FakeRetriever([])

    RerankingRetriever(first_stage, FakeReranker(), candidates=20).retrieve(
        "q", k=3, doc_id="doc-a"
    )

    assert first_stage.calls == [("q", 20, "doc-a")]


def test_retrieve_asks_for_k_when_k_exceeds_candidates():
    first_stage = FakeRetriever([])

    RerankingRetriever(first_stage, FakeReranker(), candidates=5).retrieve("q", k=8)

    assert first_stage.calls == [("q", 8, None)]


def test_retrieve_rejects_k_below_one():
    with pytest.raises(ValueError):
        RerankingRetriever(FakeRetriever([]), FakeReranker()).retrieve("q", k=0)


def test_rejects_candidates_below_one():
    with pytest.raises(ValueError):
        RerankingRetriever(FakeRetriever([]), FakeReranker(), candidates=0)
