import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import Settings
from app.ingestion.models import Chunk
from app.retrieval.models import SearchResult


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

    def search(
        self, query_vector: list[float], k: int, doc_id: str | None = None
    ) -> list[SearchResult]:
        """The k chunks closest to query_vector, best first, optionally within one document."""
        if k < 1:
            raise ValueError("k must be at least 1")
        result = self._collection.query(
            query_embeddings=[query_vector],
            n_results=k,
            where={"doc_id": doc_id} if doc_id is not None else None,
            include=["documents", "metadatas", "distances"],
        )
        # Chroma's cosine distance is 1 - similarity; turn it back into a similarity.
        return [
            _to_result(chunk_id, text, metadata, 1.0 - distance)
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
                strict=True,
            )
        ]

    def get_chunks(self, doc_id: str | None = None) -> list[SearchResult]:
        """Every stored chunk, in document order, optionally for one document.

        These are not ranked, so score is 0.0 and means nothing.
        """
        result = self._collection.get(
            where={"doc_id": doc_id} if doc_id is not None else None,
            include=["documents", "metadatas"],
        )
        rows = sorted(
            zip(result["ids"], result["documents"], result["metadatas"], strict=True),
            key=lambda row: (row[2]["doc_id"], row[2]["chunk_index"]),
        )
        return [_to_result(chunk_id, text, metadata, 0.0) for chunk_id, text, metadata in rows]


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


def _to_result(chunk_id: str, text: str, metadata: dict, score: float) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id=metadata["doc_id"],
        filename=metadata["filename"],
        text=text,
        score=score,
        start_char=metadata["start_char"],
        end_char=metadata["end_char"],
        page_start=metadata.get("page_start"),
        page_end=metadata.get("page_end"),
    )
