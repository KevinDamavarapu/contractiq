from collections.abc import Sequence, Set


def first_relevant_rank(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> int | None:
    """1-based position of the first relevant chunk in retrieved_ids, or None if there is none."""
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return rank
    return None


def hit_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """1.0 if any relevant chunk is in the top k results, else 0.0."""
    if k < 1:
        raise ValueError("k must be at least 1")
    rank = first_relevant_rank(retrieved_ids, relevant_ids)
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    """1 / rank of the first relevant chunk; 0.0 if none was retrieved. Averaged, this is MRR."""
    rank = first_relevant_rank(retrieved_ids, relevant_ids)
    return 1.0 / rank if rank is not None else 0.0
