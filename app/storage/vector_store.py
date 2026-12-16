import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import Settings
from app.ingestion.models import Chunk


class VectorStore:
    """Chunk vectors and metadata in a local, persistent Chroma collection."""

    def __init__(self, settings: Settings) -> None:
        client = chromadb.PersistentClient(
            path=settings.chroma_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = client.get_or_create_collection(
            settings.chroma_collection,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def replace_document(
        self, doc_id: str, filename: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> None:
        """Store a document's chunks, removing any chunks stored for it before."""
        if len(chunks) != len(vectors):
            raise ValueError("need exactly one vector per chunk")
        if any(chunk.doc_id != doc_id for chunk in chunks):
            raise ValueError("all chunks must belong to doc_id")

        self.delete_document(doc_id)
        if not chunks:
            return
        self._collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=vectors,
            documents=[chunk.text for chunk in chunks],
            metadatas=[_metadata(chunk, filename) for chunk in chunks],
        )

    def delete_document(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})

    def count(self, doc_id: str | None = None) -> int:
        """Number of stored chunks, in total or for one document."""
        if doc_id is None:
            return self._collection.count()
        return len(self._collection.get(where={"doc_id": doc_id}, include=[])["ids"])


def _metadata(chunk: Chunk, filename: str) -> dict[str, str | int]:
    """Chroma rejects None values, so page keys are only set for paginated formats."""
    metadata: dict[str, str | int] = {
        "doc_id": chunk.doc_id,
        "filename": filename,
        "chunk_index": chunk.chunk_index,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
    }
    if chunk.page_start is not None:
        metadata["page_start"] = chunk.page_start
        metadata["page_end"] = chunk.page_end
    return metadata
