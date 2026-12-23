import pytest

from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import SearchResult


def result(chunk_id: str, score: float = 1.0) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id="doc-a",
        filename="a.pdf",
        text=f"text of {chunk_id}",
        score=score,
        start_char=0,
        end_char=10,
    )


class FakeRetriever:
    """Returns a fixed ranking and records how it was called."""

    def __init__(self, chunk_ids):
        self.chunk_ids = chunk_ids
        self.calls = []

    def retrieve(self, query, k, doc_id=None):
        self.calls.append((query, k, doc_id))
        # Scores on very different scales, to show RRF ignores them.
        return [result(cid, score=1000.0 - i) for i, cid in enumerate(self.chunk_ids)][:k]


def test_fuses_rankings_with_reciprocal_rank_fusion():
    semantic = FakeRetriever(["A", "B", "C"])
    bm25 = FakeRetriever(["C", "A", "D"])

    results = HybridRetriever([semantic, bm25]).retrieve("query", k=4)

    assert [r.chunk_id for r in results] == ["A", "C", "B", "D"]
    assert results[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert results[3].score == pytest.approx(1 / 63)


def test_chunk_found_by_both_beats_top_hit_of_one():
    filler = [f"x{i}" for i in range(7)]
    semantic = FakeRetriever(["only-semantic", *filler, "both"])
    bm25 = FakeRetriever([f"y{i}" for i in range(7)] + ["z", "both"])

    results = HybridRetriever([semantic, bm25]).retrieve("query", k=1)

    assert results[0].chunk_id == "both"


def test_asks_every_retriever_for_candidates_and_passes_doc_id():
    semantic = FakeRetriever(["A"])
    bm25 = FakeRetriever(["B"])

    HybridRetriever([semantic, bm25], candidates=20).retrieve("query", k=3, doc_id="doc-a")

    assert semantic.calls == [("query", 20, "doc-a")]
    assert bm25.calls == [("query", 20, "doc-a")]


def test_asks_for_k_when_k_exceeds_candidates():
    semantic = FakeRetriever(["A"])

    HybridRetriever([semantic], candidates=5).retrieve("query", k=8)

    assert semantic.calls == [("query", 8, None)]


def test_returns_at_most_k_results():
    retriever = HybridRetriever([FakeRetriever(["A", "B", "C"]), FakeRetriever(["D", "E"])])

    assert len(retriever.retrieve("query", k=2)) == 2


def test_ties_keep_the_first_retrievers_order():
    results = HybridRetriever([FakeRetriever(["A", "B"]), FakeRetriever(["B", "A"])]).retrieve(
        "query", k=2
    )

    assert [r.chunk_id for r in results] == ["A", "B"]


def test_no_results_from_any_retriever_gives_empty_list():
    assert HybridRetriever([FakeRetriever([]), FakeRetriever([])]).retrieve("query", k=3) == []


def test_rejects_k_below_one():
    with pytest.raises(ValueError):
        HybridRetriever([FakeRetriever(["A"])]).retrieve("query", k=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"retrievers": []},
        {"retrievers": [FakeRetriever([])], "rrf_k": -1},
        {"retrievers": [FakeRetriever([])], "candidates": 0},
    ],
)
def test_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        HybridRetriever(**kwargs)
