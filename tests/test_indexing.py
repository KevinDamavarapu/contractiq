import pytest

from app.core.config import Settings
from app.indexing import index_document
from app.storage.vector_store import VectorStore


class FakeEmbedder:
    """Stands in for Embedder: same method, no model, instant."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, float(i), 0.5] for i in range(len(texts))]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        chroma_path=str(tmp_path / "db"),
        chroma_collection="test_chunks",
        chunk_size=500,
        chunk_overlap=50,
    )


@pytest.fixture
def contract(tmp_path):
    path = tmp_path / "contract.txt"
    path.write_text("This Agreement starts today.\n\n" * 200, encoding="utf-8")
    return path


def test_index_document_stores_every_chunk(contract, settings):
    store = VectorStore(settings)

    stored = index_document(contract, FakeEmbedder(), store, settings)

    assert stored > 1
    assert store.count() == stored


def test_indexing_the_same_file_twice_does_not_duplicate(contract, settings):
    store = VectorStore(settings)

    first = index_document(contract, FakeEmbedder(), store, settings)
    index_document(contract, FakeEmbedder(), store, settings)

    assert store.count() == first
