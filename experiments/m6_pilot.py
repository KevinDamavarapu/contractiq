"""M6 pilot: answer a few labelled questions to see the results and measure the API cost."""

import json
import random
import time
from pathlib import Path

from app.embeddings.embedder import Embedder
from app.evaluation.cuad import AnswerCase, build_answer_cases
from app.generation.llm import ClaudeClient, TokenUsage
from app.generation.service import AnswerService
from app.ingestion.loaders import load_document
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.rerank import Reranker, RerankingRetriever
from app.retrieval.semantic import SemanticRetriever
from app.storage.vector_store import VectorStore
from experiments.m4_retrieval_comparison import CUAD_JSON, SAMPLE_DIR, eval_settings

OUTPUT = Path("data/processed/m6_pilot.jsonl")
PER_GROUP = 5
SEED = 42
# Claude Opus 5.6 prices in USD per million tokens, checked 2026-12-29.
INPUT_PRICE = 4.0
OUTPUT_PRICE = 20.0


def load_cases() -> list[AnswerCase]:
    """Every answer case of the labelled sample contracts."""
    entries = {e["title"]: e for e in json.loads(CUAD_JSON.read_text(encoding="utf-8"))["data"]}
    cases = []
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.stem in entries:
            cases.extend(build_answer_cases(entries[path.stem], load_document(path).doc_id))
    return cases


def pick_pilot(cases: list[AnswerCase]) -> list[AnswerCase]:
    """The same random PER_GROUP answerable and PER_GROUP unanswerable cases on every run."""
    rng = random.Random(SEED)
    answerable = [case for case in cases if case.answerable]
    unanswerable = [case for case in cases if not case.answerable]
    return rng.sample(answerable, PER_GROUP) + rng.sample(unanswerable, PER_GROUP)


def cost(usage: TokenUsage) -> float:
    """Price of the tokens in USD."""
    return (usage.input_tokens * INPUT_PRICE + usage.output_tokens * OUTPUT_PRICE) / 1_000_000


def main() -> None:
    settings = eval_settings()
    cases = load_cases()
    pilot = pick_pilot(cases)
    store = VectorStore(settings)
    if any(store.count(case.doc_id) == 0 for case in pilot):
        raise SystemExit("Run python -m experiments.m4_retrieval_comparison first to index.")

    embedder = Embedder(settings)
    hybrid = HybridRetriever([SemanticRetriever(embedder, store), BM25Retriever(store)])
    retriever = RerankingRetriever(hybrid, Reranker(settings), settings.rerank_candidates)
    llm = ClaudeClient(settings)
    service = AnswerService(retriever, llm)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with OUTPUT.open("w", encoding="utf-8") as file:
        for case in pilot:
            answer = service.answer(case.question, doc_id=case.doc_id)
            record = {"case": case.model_dump(), "answer": answer.model_dump()}
            file.write(json.dumps(record) + "\n")
            file.flush()

            print(f"\n[{case.category}] {case.question}")
            print(f"  answerable: {case.answerable}  answered: {answer.sufficient_evidence}")
            for text in case.expected:
                print(f"  expected: {' '.join(text.split())[:150]}")
            for statement in answer.statements:
                print(f"  got: {statement.text}")
            for text in answer.rejected:
                print(f"  rejected: {text}")
    seconds = time.perf_counter() - start

    usage = llm.usage
    print(f"\n{usage.calls} calls in {seconds:.0f} s")
    print(f"tokens in/out: {usage.input_tokens} / {usage.output_tokens}")
    print(f"cost: ${cost(usage):.3f}")
    print(f"estimate for all {len(cases)}: ${cost(usage) / usage.calls * len(cases):.2f}")


if __name__ == "__main__":
    main()
