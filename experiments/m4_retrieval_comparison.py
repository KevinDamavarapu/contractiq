"""M4 experiment: compare semantic, BM25, hybrid and reranked retrieval on CUAD questions."""

import json
import re
import statistics
import time
from pathlib import Path

from app.core.config import Settings
from app.embeddings.embedder import Embedder
from app.evaluation.cuad import EvalQuery, build_queries
from app.evaluation.metrics import hit_at_k, reciprocal_rank
from app.ingestion.chunker import chunk_document
from app.ingestion.loaders import load_document
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import Retriever
from app.retrieval.rerank import Reranker, RerankingRetriever
from app.retrieval.semantic import SemanticRetriever
from app.storage.vector_store import VectorStore

SAMPLE_DIR = Path("data/sample")
CUAD_JSON = Path("data/raw/CUAD_v1/CUAD_v1.json")
KS = (1, 3, 5)


def eval_settings() -> Settings:
    """App settings, but a collection named after everything that decides what gets stored.

    Contracts already in the collection are skipped, so a change of embedding model or chunk
    settings must lead to a different collection, never to reusing stale vectors.
    """
    settings = Settings()
    model = re.sub(r"[^a-z0-9]+", "-", settings.embedding_model_name.lower()).strip("-")
    name = f"eval-{model}-{settings.chunk_size}-{settings.chunk_overlap}"
    return settings.model_copy(update={"chroma_collection": name})


def index_samples(settings: Settings, embedder: Embedder, store: VectorStore) -> list[EvalQuery]:
    """Index each labelled sample contract (unless already stored) and build its queries."""
    entries = {e["title"]: e for e in json.loads(CUAD_JSON.read_text(encoding="utf-8"))["data"]}
    queries = []
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() != ".pdf" or path.stem not in entries:
            continue
        doc = load_document(path)
        chunks = chunk_document(doc, settings.chunk_size, settings.chunk_overlap)
        if store.count(doc.doc_id) == len(chunks):
            print(f"already indexed: {path.name}")
        else:
            start = time.perf_counter()
            vectors = embedder.embed_documents([chunk.text for chunk in chunks])
            store.replace_document(doc.doc_id, doc.filename, chunks, vectors)
            seconds = time.perf_counter() - start
            print(f"indexed {len(chunks)} chunks in {seconds:.0f} s: {path.name}")
        queries.extend(build_queries(entries[path.stem], doc.doc_id, doc.full_text, chunks))
    return queries


def evaluate(retriever: Retriever, queries: list[EvalQuery]) -> dict[str, float]:
    """Mean Hit@k for each k in KS, MRR, and mean seconds per query."""
    hits = {k: [] for k in KS}
    reciprocal_ranks = []
    start = time.perf_counter()
    for query in queries:
        results = retriever.retrieve(query.query, k=max(KS), doc_id=query.doc_id)
        ids = [result.chunk_id for result in results]
        for k in KS:
            hits[k].append(hit_at_k(ids, query.relevant_chunk_ids, k))
        reciprocal_ranks.append(reciprocal_rank(ids, query.relevant_chunk_ids))
    seconds = (time.perf_counter() - start) / len(queries)
    scores = {f"hit@{k}": statistics.mean(values) for k, values in hits.items()}
    return scores | {"mrr": statistics.mean(reciprocal_ranks), "s/query": seconds}


def main() -> None:
    settings = eval_settings()
    embedder = Embedder(settings)
    store = VectorStore(settings)
    queries = index_samples(settings, embedder, store)
    print(f"\n{len(queries)} labelled queries, collection {settings.chroma_collection!r}\n")

    # BM25 snapshots the store when it is built, so build it only after indexing.
    semantic = SemanticRetriever(embedder, store)
    bm25 = BM25Retriever(store)
    hybrid = HybridRetriever([semantic, bm25])
    retrievers = {
        "semantic": semantic,
        "bm25": bm25,
        "hybrid": hybrid,
        "hybrid+rerank": RerankingRetriever(
            hybrid, Reranker(settings), candidates=settings.rerank_candidates
        ),
    }

    columns = [f"hit@{k}" for k in KS] + ["mrr", "s/query"]
    print(f"{'retriever':14}" + "".join(f"{c:>9}" for c in columns))
    for name, retriever in retrievers.items():
        scores = evaluate(retriever, queries)
        print(f"{name:14}" + "".join(f"{scores[c]:9.3f}" for c in columns))


if __name__ == "__main__":
    main()
