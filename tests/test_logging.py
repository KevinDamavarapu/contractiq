import logging

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_answer_service, get_user_store
from app.generation.llm import GenerationError
from app.main import app
from app.storage.user_store import UserStore


class FailingService:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def answer(self, question: str, doc_id: str) -> None:
        raise self.error


@pytest.fixture
def ask(tmp_path):
    """Send a valid /ask request to a service that fails with the given error."""
    users = UserStore(str(tmp_path / "users.db"))
    key = users.create_user("alice")
    users.grant_access(users.find_by_key(key).id, "doc")
    app.dependency_overrides[get_user_store] = lambda: users

    def send(error: Exception):
        app.dependency_overrides[get_answer_service] = lambda: FailingService(error)
        client = TestClient(app, raise_server_exceptions=False)
        body = {"question": "SECRET question", "doc_id": "doc"}
        return client.post("/ask", json=body, headers={"X-API-Key": key}), key

    yield send
    app.dependency_overrides.clear()


def test_every_request_gets_its_own_id_and_one_log_line(caplog):
    caplog.set_level(logging.INFO, logger="app")
    client = TestClient(app)
    ids = [client.get("/health").headers["X-Request-ID"] for _ in range(2)]
    assert ids[0] != ids[1]
    assert [record.request_id for record in caplog.records] == ids
    assert "path='/health' status=200" in caplog.records[0].getMessage()


def test_error_line_and_request_line_share_the_request_id(caplog, ask):
    caplog.set_level(logging.INFO, logger="app")
    response, _ = ask(GenerationError("no answer"))
    assert response.status_code == 502
    assert len(caplog.records) == 3
    assert {r.request_id for r in caplog.records} == {response.headers["X-Request-ID"]}


def test_crash_is_logged_as_500_without_the_question_or_the_key(caplog, ask):
    caplog.set_level(logging.INFO, logger="app")
    response, key = ask(RuntimeError("bug"))
    assert response.status_code == 500
    assert "path='/ask' status=500" in caplog.text
    assert "SECRET" not in caplog.text
    assert key not in caplog.text
