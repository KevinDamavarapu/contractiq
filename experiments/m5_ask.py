"""M5 experiment: ask one question about one sample contract and print the verified answer."""

import sys
from pathlib import Path

from app.embeddings.embedder import Embedder
from app.generation.llm import ClaudeClient
from app.generation.service import AnswerService
from app.indexing import index_document
from app.ingestion.loaders import load_document
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.rerank import Reranker, RerankingRetriever
from app.retrieval.semantic import SemanticRetriever
from app.storage.vector_store import VectorStore
from experiments.m4_retrieval_comparison import SAMPLE_DIR, eval_settings

CONTRACT = SAMPLE_DIR / "UAGHINC_04_14_2004-EX-10.18-MAINTENANCE AGREEMENT.PDF"


def main(question: str, path: Path = CONTRACT) -> None:
    settings = eval_settings()
    embedder = Embedder(settings)
    store = VectorStore(settings)
    doc_id = load_document(path).doc_id
    if store.count(doc_id) == 0:
        index_document(path, embedder, store, settings)

    hybrid = HybridRetriever([SemanticRetriever(embedder, store), BM25Retriever(store)])
    retriever = RerankingRetriever(hybrid, Reranker(settings), settings.rerank_candidates)
    service = AnswerService(retriever, ClaudeClient(settings))
    answer = service.answer(question, doc_id=doc_id)

    print(f"\nsufficient evidence: {answer.sufficient_evidence}")
    for statement in answer.statements:
        print(f"\n- {statement.text}")
        for citation in statement.citations:
            quote = " ".join(citation.quote.split())
            print(f'    p.{citation.page_start}-{citation.page_end} "{quote}"')
    for text in answer.rejected:
        print(f"\nREJECTED (no verified quote): {text}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python -m experiments.m5_ask "your question"')
    main(sys.argv[1])
