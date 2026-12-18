import pytest

from app.core.config import Settings
from app.storage.vector_store import VectorStore


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(chroma_path=str(tmp_path), chroma_collection="test_chunks")


@pytest.fixture
def store(settings) -> VectorStore:
    return VectorStore(settings)
