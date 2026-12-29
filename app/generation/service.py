"""Answer a question from the indexed contracts: retrieve, generate, verify."""

from app.generation.llm import LLMClient
from app.generation.prompt import SYSTEM_PROMPT, build_user_message
from app.generation.verify import VerifiedAnswer, verify_answer
from app.retrieval.models import Retriever


class AnswerService:
    """Runs the whole question-answering pipeline."""

    def __init__(self, retriever: Retriever, llm: LLMClient, top_k: int = 5) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self._retriever = retriever
        self._llm = llm
        self._top_k = top_k

    def answer(self, question: str, doc_id: str | None = None) -> VerifiedAnswer:
        """Answer from the top_k passages, optionally limited to one document."""
        if not question.strip():
            raise ValueError("question must not be blank")
        results = self._retriever.retrieve(question, k=self._top_k, doc_id=doc_id)
        if not results:
            return VerifiedAnswer(
                sufficient_evidence=False, statements=[], rejected=[], passages=[]
            )
        generated = self._llm.generate(SYSTEM_PROMPT, build_user_message(question, results))
        return verify_answer(generated, results)
