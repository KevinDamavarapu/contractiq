from itertools import pairwise

import pytest
from pydantic import ValidationError

from app.ingestion.chunker import chunk_document
from app.ingestion.models import Chunk, FileType, LoadedDocument, Page

CLAUSE = "The Licensee shall pay all fees within thirty days of invoice. "


def make_doc(
    pages: list[str],
    file_type: FileType = FileType.PDF,
    page_numbers: list[int] | None = None,
) -> LoadedDocument:
    """Build a LoadedDocument directly, skipping the loaders."""
    if file_type is not FileType.PDF:
        page_numbers = [None] * len(pages)
    elif page_numbers is None:
        page_numbers = list(range(1, len(pages) + 1))
    return LoadedDocument(
        doc_id="doc123",
        filename=f"contract.{file_type}",
        file_type=file_type,
        pages=tuple(Page(page_number=n, text=t) for t, n in zip(pages, page_numbers, strict=True)),
    )


# A realistic mix: paragraphs, long sentences, line breaks and one giant "word".
MIXED_DOC = make_doc(
    [
        "1. DEFINITIONS\n\n" + CLAUSE * 6 + "\n\n2. TERM\nThis Agreement starts today.",
        CLAUSE * 10 + "\n" + "x" * 250,
        "3. GOVERNING LAW\n\nThis Agreement is governed by the laws of New York.",
    ]
)
SIZES = [(1000, 200), (200, 50), (50, 0), (37, 10)]


@pytest.mark.parametrize(("size", "overlap"), SIZES)
def test_chunk_text_matches_its_offsets(size, overlap):
    full_text = MIXED_DOC.full_text
    for chunk in chunk_document(MIXED_DOC, size, overlap):
        assert full_text[chunk.start_char : chunk.end_char] == chunk.text


@pytest.mark.parametrize(("size", "overlap"), SIZES)
def test_no_chunk_exceeds_chunk_size(size, overlap):
    assert all(len(c.text) <= size for c in chunk_document(MIXED_DOC, size, overlap))


@pytest.mark.parametrize(("size", "overlap"), SIZES)
def test_every_non_whitespace_char_is_covered(size, overlap):
    full_text = MIXED_DOC.full_text
    covered = [False] * len(full_text)
    for chunk in chunk_document(MIXED_DOC, size, overlap):
        covered[chunk.start_char : chunk.end_char] = [True] * len(chunk.text)
    missing = [i for i, ch in enumerate(full_text) if not ch.isspace() and not covered[i]]
    assert missing == []


@pytest.mark.parametrize(("size", "overlap"), SIZES)
def test_chunks_are_ordered_and_indexed(size, overlap):
    chunks = chunk_document(MIXED_DOC, size, overlap)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(a.start_char < b.start_char for a, b in pairwise(chunks))


def test_short_document_is_one_stripped_chunk():
    chunks = chunk_document(make_doc(["  Short contract.  \n"]))
    assert len(chunks) == 1
    assert chunks[0].text == "Short contract."


def test_prefers_paragraph_boundaries():
    para_a, para_b = "A" * 60, "B" * 60
    chunks = chunk_document(make_doc([f"{para_a}\n\n{para_b}"]), chunk_size=100, chunk_overlap=0)
    assert [c.text for c in chunks] == [para_a, para_b]


def test_long_paragraph_splits_at_sentence_ends():
    chunks = chunk_document(make_doc([CLAUSE * 5]), chunk_size=150, chunk_overlap=0)
    assert len(chunks) > 1
    assert all(c.text.endswith(".") for c in chunks)


def test_word_longer_than_chunk_size_is_hard_cut():
    chunks = chunk_document(make_doc(["x" * 25]), chunk_size=10, chunk_overlap=0)
    assert [len(c.text) for c in chunks] == [10, 10, 5]


def test_overlap_repeats_text_from_previous_chunk():
    chunks = chunk_document(make_doc([CLAUSE * 10]), chunk_size=200, chunk_overlap=80)
    assert all(b.start_char < a.end_char for a, b in pairwise(chunks))


def test_zero_overlap_means_no_shared_text():
    chunks = chunk_document(make_doc([CLAUSE * 10]), chunk_size=200, chunk_overlap=0)
    assert all(b.start_char >= a.end_char for a, b in pairwise(chunks))


def test_clause_across_page_break_stays_in_one_chunk():
    doc = make_doc(["The Licensee shall pay", "all fees within thirty days."])
    [chunk] = chunk_document(doc, chunk_size=1000)
    assert (chunk.page_start, chunk.page_end) == (1, 2)


def test_page_numbers_follow_original_numbering():
    doc = make_doc(["A" * 50, "B" * 50], page_numbers=[1, 3])
    chunks = chunk_document(doc, chunk_size=50, chunk_overlap=0)
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (3, 3)]


@pytest.mark.parametrize("file_type", [FileType.DOCX, FileType.TXT])
def test_unpaginated_formats_have_no_page_numbers(file_type):
    doc = make_doc([CLAUSE * 5], file_type=file_type)
    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=20)
    assert all(c.page_start is None and c.page_end is None for c in chunks)


def test_chunking_is_deterministic():
    first = chunk_document(MIXED_DOC, 200, 50)
    second = chunk_document(MIXED_DOC, 200, 50)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert first == second


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-5, 0), (100, 100), (100, -1)])
def test_invalid_settings_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_document(MIXED_DOC, size, overlap)


def test_chunk_rejects_text_that_does_not_match_span():
    with pytest.raises(ValidationError, match="text length"):
        Chunk(doc_id="d", chunk_index=0, text="abc", start_char=0, end_char=5)


def test_chunk_rejects_half_set_pages():
    with pytest.raises(ValidationError, match="both"):
        Chunk(doc_id="d", chunk_index=0, text="abc", start_char=0, end_char=3, page_start=1)
