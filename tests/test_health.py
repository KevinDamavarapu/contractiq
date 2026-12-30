from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app

client = TestClient(app)


def test_health_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert set(body) == {"status", "app", "version", "environment"}


def test_health_reports_injected_settings() -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(environment="test")
    try:
        response = client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.json()["environment"] == "test"


def test_pipeline_is_loaded_at_startup(monkeypatch) -> None:
    loads = []
    monkeypatch.setattr("app.main.get_answer_service", lambda: loads.append("loaded"))
    with TestClient(app) as started:
        assert loads == ["loaded"]
        assert started.get("/health").status_code == 200
    assert loads == ["loaded"]
