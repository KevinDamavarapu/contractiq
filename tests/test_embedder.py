import math

import pytest

from app.core.config import Settings
from app.embeddings.embedder import Embedder

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def dot(a: list[float], b: list[float]) -> float:
    """Dot product; for unit vectors this is the cosine similarity."""
    return sum(x * y for x, y in zip(a, b, strict=True))


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    """Load the real model once and share it across all tests in this file."""
    settings = Settings(
        embedding_model_name="BAAI/bge-small-en-v1.5",
        embedding_device="cpu",
        embedding_query_prefix=BGE_QUERY_PREFIX,
    )
    return Embedder(settings)


def test_embed_documents_returns_one_unit_vector_per_text(embedder):
    vectors = embedder.embed_documents(["first text", "second text", "third text"])

    assert len(vectors) == 3
    assert all(len(v) == 384 for v in vectors)
    assert all(math.isclose(sum(x * x for x in v), 1.0, abs_tol=1e-5) for v in vectors)


def test_embed_documents_keeps_input_order(embedder):
    texts = [
        "Either party may terminate this Agreement upon 30 days written notice.",
        "The Licensee shall pay royalties quarterly.",
        "This Agreement is governed by the laws of the State of New York.",
    ]

    forward = embedder.embed_documents(texts)
    backward = embedder.embed_documents(list(reversed(texts)))

    for vector, same_text_vector in zip(forward, reversed(backward), strict=True):
        assert math.isclose(dot(vector, same_text_vector), 1.0, abs_tol=1e-4)
    assert dot(forward[0], forward[1]) < 0.9


def test_embed_documents_returns_empty_list_for_no_texts(embedder):
    assert embedder.embed_documents([]) == []


def test_embed_query_returns_one_unit_vector(embedder):
    vector = embedder.embed_query("What is the notice period for termination?")

    assert len(vector) == 384
    assert math.isclose(dot(vector, vector), 1.0, abs_tol=1e-5)


def test_embed_query_adds_query_prefix(embedder):
    query = "What is the notice period for termination?"

    vector = embedder.embed_query(query)
    with_prefix = embedder.embed_documents([BGE_QUERY_PREFIX + query])[0]
    without_prefix = embedder.embed_documents([query])[0]

    assert math.isclose(dot(vector, with_prefix), 1.0, abs_tol=1e-4)
    assert dot(vector, without_prefix) < 0.99


@pytest.mark.parametrize(
    ("query", "expected_index"),
    [
        ("How much notice is needed to terminate the agreement?", 0),
        ("When are royalty payments due?", 1),
        ("Which state's law applies?", 2),
    ],
)
def test_query_is_closest_to_the_passage_that_answers_it(embedder, query, expected_index):
    passages = [
        "Either party may terminate this Agreement upon 30 days written notice.",
        "The Licensee shall pay royalties quarterly.",
        "This Agreement is governed by the laws of the State of New York.",
    ]

    passage_vectors = embedder.embed_documents(passages)
    query_vector = embedder.embed_query(query)
    scores = [dot(query_vector, p) for p in passage_vectors]

    assert scores.index(max(scores)) == expected_index
