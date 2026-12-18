import pytest

from app.core.config import Settings
from app.ingestion.models import Chunk
from app.storage.vector_store import VectorStore, _metadata


def make_chunks(doc_id: str, count: int, with_pages: bool = True) -> list[Chunk]:
    """Build valid chunks directly, without loading or chunking a real document."""
    chunks = []
    for i in range(count):
        text = f"Clause {i} of {doc_id}."
        start = i * 100
        page = 1 if with_pages else None
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_index=i,
                text=text,
                start_char=start,
                end_char=start + len(text),
                page_start=page,
                page_end=page,
            )
        )
    return chunks


def fake_vectors(count: int) -> list[list[float]]:
    """Small distinct vectors; the store does not care where vectors come from."""
    return [[1.0, float(i), 0.5] for i in range(count)]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(chroma_path=str(tmp_path), chroma_collection="test_chunks")


@pytest.fixture
def store(settings) -> VectorStore:
    return VectorStore(settings)


def test_replace_document_stores_one_record_per_chunk(store):
    store.replace_document("doc_a", "a.pdf", make_chunks("doc_a", 3), fake_vectors(3))

    assert store.count() == 3
    assert store.count("doc_a") == 3


def test_replace_document_removes_chunks_from_previous_indexing(store):
    store.replace_document("doc_a", "a.pdf", make_chunks("doc_a", 3), fake_vectors(3))
    store.replace_document("doc_a", "a.pdf", make_chunks("doc_a", 2), fake_vectors(2))

    assert store.count("doc_a") == 2


def test_replace_document_leaves_other_documents_alone(store):
    store.replace_document("doc_a", "a.pdf", make_chunks("doc_a", 3), fake_vectors(3))
    store.replace_document("doc_b", "b.pdf", make_chunks("doc_b", 2), fake_vectors(2))
    store.replace_document("doc_a", "a.pdf", make_chunks("doc_a", 1), fake_vectors(1))

    assert store.count("doc_b") == 2
    assert store.count() == 3


def test_replace_document_with_no_chunks_deletes_old_ones(store):
    store.replace_document("doc_a", "a.pdf", make_chunks("doc_a", 3), fake_vectors(3))
    store.replace_document("doc_a", "a.pdf", [], [])

    assert store.count("doc_a") == 0


def test_delete_document(store):
    store.replace_document("doc_a", "a.pdf", make_chunks("doc_a", 3), fake_vectors(3))
    store.delete_document("doc_a")

    assert store.count() == 0


def test_rejects_vector_count_mismatch(store):
    with pytest.raises(ValueError, match="one vector per chunk"):
        store.replace_document("doc_a", "a.pdf", make_chunks("doc_a", 3), fake_vectors(2))
    assert store.count() == 0


def test_rejects_chunks_from_another_document(store):
    with pytest.raises(ValueError, match="belong to doc_id"):
        store.replace_document("doc_a", "a.pdf", make_chunks("doc_b", 2), fake_vectors(2))
    assert store.count() == 0


def test_data_persists_across_store_instances(settings, store):
    store.replace_document("doc_a", "a.pdf", make_chunks("doc_a", 3), fake_vectors(3))

    reopened = VectorStore(settings)

    assert reopened.count("doc_a") == 3


def test_metadata_includes_pages_for_paginated_formats():
    chunk = make_chunks("doc_a", 1, with_pages=True)[0]

    assert _metadata(chunk, "a.pdf") == {
        "doc_id": "doc_a",
        "filename": "a.pdf",
        "chunk_index": 0,
        "start_char": 0,
        "end_char": len(chunk.text),
        "page_start": 1,
        "page_end": 1,
    }


def test_metadata_omits_pages_when_format_has_none():
    chunk = make_chunks("doc_a", 1, with_pages=False)[0]

    metadata = _metadata(chunk, "a.txt")

    assert "page_start" not in metadata
    assert "page_end" not in metadata


def test_store_accepts_chunks_without_pages(store):
    store.replace_document(
        "doc_a", "a.txt", make_chunks("doc_a", 2, with_pages=False), fake_vectors(2)
    )

    assert store.count("doc_a") == 2


def test_search_returns_nearest_chunks_best_first(store):
    chunks = make_chunks("doc-a", 3)
    vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    store.replace_document("doc-a", "a.pdf", chunks, vectors)

    results = store.search([0.9, 0.1, 0.0], k=2)

    assert [r.chunk_id for r in results] == ["doc-a:0", "doc-a:1"]
    assert results[0].score > results[1].score


def test_search_score_is_cosine_similarity(store):
    store.replace_document("doc-a", "a.pdf", make_chunks("doc-a", 1), [[1.0, 0.0, 0.0]])

    [result] = store.search([1.0, 0.0, 0.0], k=1)

    assert result.score == pytest.approx(1.0, abs=1e-4)


def test_search_can_be_limited_to_one_document(store):
    store.replace_document("doc-a", "a.pdf", make_chunks("doc-a", 1), [[1.0, 0.0, 0.0]])
    store.replace_document("doc-b", "b.pdf", make_chunks("doc-b", 1), [[0.9, 0.1, 0.0]])

    results = store.search([1.0, 0.0, 0.0], k=5, doc_id="doc-b")

    assert [r.doc_id for r in results] == ["doc-b"]


def test_search_result_carries_offsets_and_filename(store):
    [chunk] = make_chunks("doc-a", 1)
    store.replace_document("doc-a", "a.pdf", [chunk], [[1.0, 0.0, 0.0]])

    [result] = store.search([1.0, 0.0, 0.0], k=1)

    assert result.filename == "a.pdf"
    assert (result.start_char, result.end_char) == (chunk.start_char, chunk.end_char)
    assert result.text == chunk.text


def test_search_rejects_k_below_one(store):
    with pytest.raises(ValueError):
        store.search([1.0, 0.0, 0.0], k=0)
