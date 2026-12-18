import pytest

from app.retrieval.semantic import SemanticRetriever
from tests.factories import make_chunks


class FakeEmbedder:
    def __init__(self):
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        raise AssertionError("retrieval must embed with embed_query, not embed_documents")


def test_retrieve_embeds_query_and_searches_store(store):
    store.replace_document(
        "doc-a", "a.pdf", make_chunks("doc-a", 2), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    embedder = FakeEmbedder()
    retriever = SemanticRetriever(embedder, store)

    results = retriever.retrieve("termination notice period", k=1)

    assert embedder.queries == ["termination notice period"]
    assert [r.chunk_id for r in results] == ["doc-a:0"]


def test_retrieve_rejects_blank_query(store):
    retriever = SemanticRetriever(FakeEmbedder(), store)
    with pytest.raises(ValueError):
        retriever.retrieve("   ", k=3)
