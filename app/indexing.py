from pathlib import Path

from app.core.config import Settings
from app.embeddings.embedder import Embedder
from app.ingestion.chunker import chunk_document
from app.ingestion.loaders import load_document
from app.storage.vector_store import VectorStore


def index_document(
    path: str | Path, embedder: Embedder, store: VectorStore, settings: Settings
) -> int:
    """Load, chunk, embed and store one document. Returns the number of chunks stored."""
    doc = load_document(path)
    chunks = chunk_document(doc, settings.chunk_size, settings.chunk_overlap)
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    store.replace_document(doc.doc_id, doc.filename, chunks, vectors)
    return len(chunks)
