import pytest

from app.ingestion.models import Chunk
from app.retrieval.bm25 import BM25Retriever, tokenize
from tests.factories import fake_vectors


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Termination, for Cause.") == ["termination", "for", "cause"]


def test_tokenize_splits_hyphens_and_keeps_numbers():
    assert tokenize("Non-compete for 30 days (Section 12.3)") == [
        "non",
        "compete",
        "for",
        "30",
        "days",
        "section",
        "12",
        "3",
    ]


def test_tokenize_blank_text_gives_no_tokens():
    assert tokenize("   \n ") == []


TEXTS = [
    "Either party may terminate this Agreement with thirty days notice.",
    "Payment is due within 45 days of invoice.",
    "This Agreement is governed by the laws of Delaware.",
    "Termination for cause requires written notice of the breach.",
]


def store_texts(store, doc_id, texts):
    """Store chunks with chosen text; make_chunks texts are too alike for keyword tests."""
    chunks = []
    start = 0
    for i, text in enumerate(texts):
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_index=i,
                text=text,
                start_char=start,
                end_char=start + len(text),
                page_start=1,
                page_end=1,
            )
        )
        start += len(text) + 2
    store.replace_document(doc_id, f"{doc_id}.pdf", chunks, fake_vectors(len(chunks)))


def test_retrieve_ranks_chunk_sharing_most_query_words_first(store):
    store_texts(store, "doc-a", TEXTS)

    results = BM25Retriever(store).retrieve("written notice of breach", k=2)

    assert results[0].chunk_id == "doc-a:3"
    assert results[0].score > results[1].score > 0


def test_word_in_half_the_chunks_still_matches(store):
    # BM25Okapi's own IDF scores this word 0; _LuceneBM25 must not.
    store_texts(store, "doc-a", TEXTS)

    results = BM25Retriever(store).retrieve("notice", k=10)

    assert {r.chunk_id for r in results} == {"doc-a:0", "doc-a:3"}


def test_retrieve_skips_chunks_with_no_shared_words(store):
    store_texts(store, "doc-a", TEXTS)

    assert BM25Retriever(store).retrieve("indemnification", k=5) == []


def test_retrieve_can_be_limited_to_one_document(store):
    store_texts(store, "doc-a", TEXTS)
    store_texts(store, "doc-b", ["Payment terms are net 30.", "Notices go to the address above."])

    results = BM25Retriever(store).retrieve("payment", k=5, doc_id="doc-b")

    assert [r.chunk_id for r in results] == ["doc-b:0"]


def test_refresh_picks_up_newly_indexed_documents(store):
    store_texts(store, "doc-a", TEXTS)
    retriever = BM25Retriever(store)
    store_texts(store, "doc-b", ["Payment terms are net 30.", "Notices go to the address above."])

    assert [r.chunk_id for r in retriever.retrieve("payment", k=5)] == ["doc-a:1"]
    retriever.refresh()
    assert {r.chunk_id for r in retriever.retrieve("payment", k=5)} == {"doc-a:1", "doc-b:0"}


def test_retrieve_on_empty_store_returns_empty_list(store):
    assert BM25Retriever(store).retrieve("termination", k=3) == []


def test_query_without_word_tokens_returns_empty_list(store):
    store_texts(store, "doc-a", TEXTS)

    assert BM25Retriever(store).retrieve("???", k=3) == []


def test_retrieve_rejects_blank_query(store):
    with pytest.raises(ValueError):
        BM25Retriever(store).retrieve("   ", k=3)


def test_retrieve_rejects_k_below_one(store):
    with pytest.raises(ValueError):
        BM25Retriever(store).retrieve("notice", k=0)
