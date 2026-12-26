import pytest

from app.evaluation.metrics import first_relevant_rank, hit_at_k, reciprocal_rank

RETRIEVED = ["c", "a", "b"]


def test_first_relevant_rank_counts_from_one():
    assert first_relevant_rank(RETRIEVED, {"c"}) == 1
    assert first_relevant_rank(RETRIEVED, {"b", "a"}) == 2


def test_first_relevant_rank_is_none_when_nothing_relevant_was_retrieved():
    assert first_relevant_rank(RETRIEVED, {"z"}) is None
    assert first_relevant_rank([], {"a"}) is None


@pytest.mark.parametrize(("k", "expected"), [(1, 0.0), (2, 1.0), (5, 1.0)])
def test_hit_at_k(k, expected):
    assert hit_at_k(RETRIEVED, {"a"}, k) == expected


def test_hit_at_k_rejects_k_below_one():
    with pytest.raises(ValueError):
        hit_at_k(RETRIEVED, {"a"}, 0)


@pytest.mark.parametrize(
    ("relevant", "expected"), [({"c"}, 1.0), ({"a"}, 0.5), ({"b"}, 1 / 3), ({"z"}, 0.0)]
)
def test_reciprocal_rank(relevant, expected):
    assert reciprocal_rank(RETRIEVED, relevant) == pytest.approx(expected)


def test_reciprocal_rank_uses_only_the_first_relevant_chunk():
    assert reciprocal_rank(RETRIEVED, {"a", "b"}) == 0.5
