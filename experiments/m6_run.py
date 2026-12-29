"""M6 experiment: answer every labelled question and save the results; reruns resume."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import anthropic

from app.core.config import Settings
from app.embeddings.embedder import Embedder
from app.evaluation.cuad import AnswerCase
from app.generation.llm import ClaudeClient, GenerationError, TokenUsage
from app.generation.service import AnswerService
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import Retriever, SearchResult
from app.retrieval.rerank import Reranker, RerankingRetriever
from app.retrieval.semantic import SemanticRetriever
from app.storage.vector_store import VectorStore
from experiments.m4_retrieval_comparison import eval_settings
from experiments.m6_pilot import cost, load_cases

WORKERS = 5


class LockedRetriever:
    """Lets one thread retrieve at a time; the local models are not safe to share."""

    def __init__(self, retriever: Retriever) -> None:
        self._retriever = retriever
        self._lock = Lock()

    def retrieve(self, query: str, k: int, doc_id: str | None = None) -> list[SearchResult]:
        with self._lock:
            return self._retriever.retrieve(query, k, doc_id=doc_id)


def output_path(settings: Settings) -> Path:
    """One file per configuration, so results of different setups never mix."""
    chunks = f"{settings.chunk_size}-{settings.chunk_overlap}"
    name = f"m6-{settings.llm_model_name}-{settings.llm_effort}-{chunks}.jsonl"
    return Path("data/processed") / name


def load_records(path: Path) -> list[dict]:
    """The answers saved so far."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def answer_case(
    case: AnswerCase, retriever: Retriever, settings: Settings, client: anthropic.Anthropic
) -> dict:
    """Run the pipeline on one case; its own ClaudeClient keeps its token count separate."""
    llm = ClaudeClient(settings, client)
    answer = AnswerService(retriever, llm).answer(case.question, doc_id=case.doc_id)
    return {"case": case.model_dump(), "answer": answer.model_dump(), "usage": vars(llm.usage)}


def main(limit: int | None = None) -> None:
    settings = eval_settings()
    if settings.llm_api_key is None:
        raise SystemExit("LLM_API_KEY is not set in .env")
    path = output_path(settings)
    done = {(r["case"]["doc_id"], r["case"]["category"]) for r in load_records(path)}
    cases = load_cases()
    todo = [case for case in cases if (case.doc_id, case.category) not in done][:limit]
    print(f"{len(done)} of {len(cases)} already answered, running {len(todo)}")

    store = VectorStore(settings)
    if any(store.count(doc_id) == 0 for doc_id in {case.doc_id for case in todo}):
        raise SystemExit("Run python -m experiments.m4_retrieval_comparison first to index.")
    embedder = Embedder(settings)
    hybrid = HybridRetriever([SemanticRetriever(embedder, store), BM25Retriever(store)])
    retriever = LockedRetriever(
        RerankingRetriever(hybrid, Reranker(settings), settings.rerank_candidates)
    )
    client = anthropic.Anthropic(api_key=settings.llm_api_key.get_secret_value())

    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    failed = 0
    executor = ThreadPoolExecutor(WORKERS)
    try:
        futures = [executor.submit(answer_case, c, retriever, settings, client) for c in todo]
        with path.open("a", encoding="utf-8") as file:
            for number, future in enumerate(as_completed(futures), start=1):
                try:
                    record = future.result()
                except GenerationError as exc:
                    failed += 1
                    print(f"failed: {exc}")
                    continue
                file.write(json.dumps(record) + "\n")
                file.flush()
                if number % 20 == 0:
                    print(f"{number}/{len(todo)}")
    finally:
        # On Ctrl+C, drop the questions that have not started instead of paying for them.
        executor.shutdown(cancel_futures=True)

    records = load_records(path)
    total = sum(cost(TokenUsage(**record["usage"])) for record in records)
    print(f"\n{len(todo)} questions in {time.perf_counter() - start:.0f} s, {failed} failed")
    print(f"{len(records)} of {len(cases)} answers saved in {path}, total cost ${total:.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
