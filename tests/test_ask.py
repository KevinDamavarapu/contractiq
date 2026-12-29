import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_answer_service
from app.generation.llm import GenerationError
from app.generation.verify import VerifiedAnswer, VerifiedCitation, VerifiedStatement
from app.main import app

client = TestClient(app)

CITATION = VerifiedCitation(
    chunk_id="doc:0",
    doc_id="doc",
    filename="a.pdf",
    page_start=2,
    page_end=2,
    quote="due monthly",
    start_char=9,
    end_char=20,
)
ANSWER = VerifiedAnswer(
    sufficient_evidence=True,
    statements=[VerifiedStatement(text="Fees are monthly.", citations=[CITATION])],
    rejected=["An unsupported claim."],
    passages=[],
)


class FakeService:
    def __init__(self) -> None:
        self.calls = []
        self.error = None

    def answer(self, question: str, doc_id: str | None = None) -> VerifiedAnswer:
        self.calls.append((question, doc_id))
        if self.error is not None:
            raise self.error
        return ANSWER


@pytest.fixture
def service():
    fake = FakeService()
    app.dependency_overrides[get_answer_service] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


def test_ask_returns_statements_with_citations(service):
    response = client.post("/ask", json={"question": " When are fees due? ", "doc_id": "doc"})
    assert response.status_code == 200
    body = response.json()
    assert body["sufficient_evidence"] is True
    assert body["statements"][0]["citations"][0]["page_start"] == 2
    assert service.calls == [("When are fees due?", "doc")]


def test_rejected_claims_are_counted_but_not_shown(service):
    response = client.post("/ask", json={"question": "When?"})
    assert response.json()["rejected_count"] == 1
    assert "unsupported claim" not in response.text


@pytest.mark.parametrize("body", [{}, {"question": "   "}, {"question": "x" * 1001}])
def test_invalid_question_is_rejected_before_the_pipeline_runs(service, body):
    assert client.post("/ask", json=body).status_code == 422
    assert service.calls == []


def test_generation_failure_returns_502_without_details(service):
    service.error = GenerationError("secret detail")
    response = client.post("/ask", json={"question": "When?"})
    assert response.status_code == 502
    assert "secret detail" not in response.text
