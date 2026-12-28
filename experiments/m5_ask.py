"""M5 experiment: ask one question about one sample contract and print the raw cited answer."""

import sys
from pathlib import Path

from app.embeddings.embedder import Embedder
from app.generation.llm import ClaudeClient
from app.generation.prompt import SYSTEM_PROMPT, build_user_message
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
    results = retriever.retrieve(question, k=5, doc_id=doc_id)
    for number, result in enumerate(results, start=1):
        preview = " ".join(result.text.split())[:90]
        print(f"[{number}] p.{result.page_start}-{result.page_end}  {preview}")

    answer = ClaudeClient(settings).generate(SYSTEM_PROMPT, build_user_message(question, results))
    print(f"\nsufficient evidence: {answer.sufficient_evidence}")
    for statement in answer.statements:
        print(f"\n- {statement.text}")
        for citation in statement.citations:
            print(f'    [{citation.passage}] "{citation.quote}"')


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python -m experiments.m5_ask "your question"')
    main(sys.argv[1])
