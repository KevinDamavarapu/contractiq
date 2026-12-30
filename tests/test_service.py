import logging

import pytest

from app.generation.models import Citation, GeneratedAnswer, Statement
from app.generation.prompt import SYSTEM_PROMPT
from app.generation.service import AnswerService
from app.retrieval.models import SearchResult

PASSAGE = SearchResult(
    chunk_id="doc:0",
    doc_id="doc",
    filename="a.pdf",
    text="Fees are due monthly.",
    score=1.0,
    start_char=0,
    end_char=21,
)


class FakeRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results
        self.calls = []

    def retrieve(self, query: str, k: int, doc_id: str | None = None) -> list[SearchResult]:
        self.calls.append((query, k, doc_id))
        return self.results


class FakeLLM:
    def __init__(self, quote: str = "due monthly") -> None:
        self.quote = quote
        self.calls = []

    def generate(self, system: str, user: str) -> GeneratedAnswer:
        self.calls.append((system, user))
        citation = Citation(passage=1, quote=self.quote)
        statement = Statement(text="Fees are monthly.", citations=[citation])
        return GeneratedAnswer(sufficient_evidence=True, statements=[statement])


def test_answer_runs_retrieval_generation_and_verification():
    retriever, llm = FakeRetriever([PASSAGE]), FakeLLM()
    answer = AnswerService(retriever, llm, top_k=3).answer("When are fees due?", doc_id="doc")
    assert retriever.calls == [("When are fees due?", 3, "doc")]
    system, user = llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert PASSAGE.text in user and "When are fees due?" in user
    assert answer.statements[0].citations[0].chunk_id == "doc:0"
    assert answer.passages == [PASSAGE]


def test_invented_quote_does_not_reach_the_answer():
    answer = AnswerService(FakeRetriever([PASSAGE]), FakeLLM("due yearly")).answer("When?")
    assert answer.sufficient_evidence is False
    assert answer.rejected == ["Fees are monthly."]
    assert answer.passages == [PASSAGE]


def test_no_passages_means_insufficient_evidence_without_calling_the_llm():
    llm = FakeLLM()
    answer = AnswerService(FakeRetriever([]), llm).answer("When?")
    assert answer.sufficient_evidence is False
    assert llm.calls == []


def test_blank_question_is_rejected_before_retrieval():
    retriever = FakeRetriever([PASSAGE])
    with pytest.raises(ValueError, match="blank"):
        AnswerService(retriever, FakeLLM()).answer("  ")
    assert retriever.calls == []


def test_top_k_must_be_positive():
    with pytest.raises(ValueError, match="top_k"):
        AnswerService(FakeRetriever([]), FakeLLM(), top_k=0)


def test_retrieval_is_logged_without_the_question_or_the_passages(caplog):
    caplog.set_level(logging.INFO, logger="app")
    AnswerService(FakeRetriever([PASSAGE]), FakeLLM()).answer("SECRET question")
    assert "passages=1 retrieval_seconds=" in caplog.text
    assert "SECRET" not in caplog.text
    assert PASSAGE.text not in caplog.text
