import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_answer_service, get_user_store
from app.generation.llm import GenerationError
from app.generation.verify import VerifiedAnswer, VerifiedCitation, VerifiedStatement
from app.main import app
from app.storage.user_store import UserStore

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
    app.dependency_overrides.pop(get_answer_service)


@pytest.fixture
def users(tmp_path):
    store = UserStore(str(tmp_path / "users.db"))
    app.dependency_overrides[get_user_store] = lambda: store
    yield store
    app.dependency_overrides.pop(get_user_store)


@pytest.fixture
def client(users) -> TestClient:
    """A client that sends alice's API key. She may query only the contract "doc"."""
    key = users.create_user("alice")
    users.grant_access(users.find_by_key(key).id, "doc")
    return TestClient(app, headers={"X-API-Key": key})


def test_ask_returns_statements_with_citations(client, service):
    response = client.post("/ask", json={"question": " When are fees due? ", "doc_id": "doc"})
    assert response.status_code == 200
    body = response.json()
    assert body["sufficient_evidence"] is True
    assert body["statements"][0]["citations"][0]["page_start"] == 2
    assert service.calls == [("When are fees due?", "doc")]


def test_rejected_claims_are_counted_but_not_shown(client, service):
    response = client.post("/ask", json={"question": "When?", "doc_id": "doc"})
    assert response.json()["rejected_count"] == 1
    assert "unsupported claim" not in response.text


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "   ", "doc_id": "doc"},
        {"question": "x" * 1001, "doc_id": "doc"},
        {"question": "When?"},
        {"question": "When?", "doc_id": ""},
    ],
)
def test_invalid_request_is_rejected_before_the_pipeline_runs(client, service, body):
    assert client.post("/ask", json=body).status_code == 422
    assert service.calls == []


def test_generation_failure_returns_502_without_details(client, service):
    service.error = GenerationError("secret detail")
    response = client.post("/ask", json={"question": "When?", "doc_id": "doc"})
    assert response.status_code == 502
    assert "secret detail" not in response.text


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": ""}, {"X-API-Key": "ciq_wrong"}])
def test_missing_or_wrong_key_is_rejected_before_the_pipeline_runs(users, service, headers):
    users.create_user("alice")
    response = TestClient(app).post(
        "/ask", json={"question": "When?", "doc_id": "doc"}, headers=headers
    )
    assert response.status_code == 401
    assert service.calls == []


def test_pipeline_is_not_built_for_a_wrong_key(users):
    def build_service():
        pytest.fail("the pipeline was built for an unknown user")

    app.dependency_overrides[get_answer_service] = build_service
    try:
        response = TestClient(app).post("/ask", json={"question": "When?", "doc_id": "doc"})
    finally:
        app.dependency_overrides.pop(get_answer_service)
    assert response.status_code == 401


def test_contract_of_another_user_looks_like_a_missing_one(client, users, service):
    bob = users.find_by_key(users.create_user("bob"))
    users.grant_access(bob.id, "bobs-contract")
    responses = [
        client.post("/ask", json={"question": "When?", "doc_id": doc_id})
        for doc_id in ("bobs-contract", "no-such-contract")
    ]
    assert [response.status_code for response in responses] == [404, 404]
    assert responses[0].json() == responses[1].json()
    assert service.calls == []
