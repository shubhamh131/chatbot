import json
from pathlib import Path
import time
from unittest.mock import patch

import pytest

from app.intent.intent_router import IntentRouter

# Importing the Flask module initializes the RAG index. Keep this route-focused
# suite independent from the local PyTorch/model runtime and PDF startup work.
with patch("app.rag.pipeline.run_indexing_pipeline", return_value=[{"text": "test"}]):
    import serve


@pytest.fixture
def client(monkeypatch):
    intent_path = Path(__file__).resolve().parents[1] / "intents.json"
    intents = json.loads(intent_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(serve, "intents", intents)
    monkeypatch.setattr(serve, "intent_router", IntentRouter(intents))
    monkeypatch.setattr(serve, "embedded_chunks", [{"text": "test", "embedding": [0.1]}])
    serve.app.config.update(TESTING=True)
    return serve.app.test_client()


def test_matched_intent_bypasses_rag(client, monkeypatch):
    def unexpected_rag_call(*args, **kwargs):
        pytest.fail("RAG should not run for a conversational intent")

    monkeypatch.setattr(serve, "run_query_pipeline", unexpected_rag_call)

    response = client.post("/get_response", json={"message": "Hi!"})
    body = response.get_json()

    assert response.status_code == 200
    assert set(body) == {"response", "timestamp", "status"}
    assert body["status"] == "success"
    assert isinstance(body["timestamp"], (int, float))
    assert time.time() - 5 < body["timestamp"] <= time.time()


def test_unmatched_message_is_sent_to_rag(client, monkeypatch):
    calls = []

    def fake_query(message, chunks):
        calls.append((message, chunks))
        return "RAG answer"

    monkeypatch.setattr(serve, "run_query_pipeline", fake_query)

    response = client.post(
        "/get_response", json={"message": "What are the admission requirements?"}
    )

    assert calls and calls[0][0] == "What are the admission requirements?"
    assert response.get_json()["response"] == "RAG answer"


def test_rag_unavailable_returns_graceful_error(client, monkeypatch):
    monkeypatch.setattr(serve, "embedded_chunks", None)
    response = client.post(
        "/get_response", json={"message": "What are the admission requirements?"}
    )

    assert response.status_code == 503
    assert response.get_json()["status"] == "error"
    assert "temporarily unavailable" in response.get_json()["response"]


@pytest.mark.parametrize(
    ("payload", "content_type", "expected_status"),
    [
        ("not json", "text/plain", 400),
        ({}, "application/json", 400),
        ({"message": 123}, "application/json", 400),
    ],
)
def test_invalid_request_is_rejected(client, payload, content_type, expected_status):
    response = client.post(
        "/get_response", data=json.dumps(payload), content_type=content_type
    )
    assert response.status_code == expected_status


def test_empty_and_overlong_messages_have_client_error_statuses(client):
    empty_response = client.post("/get_response", json={"message": "  "})
    too_long_response = client.post("/get_response", json={"message": "x" * 501})
    empty = empty_response.get_json()
    too_long = too_long_response.get_json()

    assert empty_response.status_code == 400
    assert too_long_response.status_code == 413
    assert empty["status"] == too_long["status"] == "error"
    assert "type something" in empty["response"]
    assert "too long" in too_long["response"]


def test_health_reports_healthy_components(client, monkeypatch):
    monkeypatch.setattr(serve, "embedded_chunks", [{"text": "chunk"}])
    response = client.get("/health")
    body = response.get_json()

    assert response.status_code == 200
    assert body["status"] == "healthy"
    assert body["ready"] is True
    assert body["components"] == {
        "flask": "healthy",
        "intent_router": "healthy",
        "intent_data": "healthy",
        "rag_index": "healthy",
    }
    assert body["indexed_chunks"] == 1


def test_health_reports_degraded_when_rag_is_unavailable(client, monkeypatch):
    monkeypatch.setattr(serve, "embedded_chunks", None)

    response = client.get("/health")
    body = response.get_json()

    assert response.status_code == 200
    assert body["status"] == "degraded"
    assert body["ready"] is False
    assert body["components"]["rag_index"] == "unavailable"


def test_health_reports_unavailable_when_all_components_are_unavailable(
    client, monkeypatch
):
    monkeypatch.setattr(serve, "intent_router", None)
    monkeypatch.setattr(serve, "intents", {"intents": []})
    monkeypatch.setattr(serve, "embedded_chunks", None)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.get_json()["status"] == "unavailable"


def test_rag_exception_is_logged_and_returns_generic_error(client, monkeypatch, caplog):
    def fail_query(*args, **kwargs):
        raise RuntimeError("sensitive provider detail")

    monkeypatch.setattr(serve, "run_query_pipeline", fail_query)

    response = client.post(
        "/get_response", json={"message": "What are the admission requirements?"}
    )

    assert response.status_code == 500
    assert response.get_json()["response"] == "I'm sorry, I encountered an error. Please try again."
    assert "sensitive provider detail" not in response.get_data(as_text=True)
    assert "Chat request processing failed." in caplog.text


def test_secret_key_requires_configuration_in_production(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)

    with pytest.raises(RuntimeError, match="SECRET_KEY must be set"):
        serve._get_secret_key("production")


def test_secret_key_uses_configured_value(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "test-secret")

    assert serve._get_secret_key("production") == "test-secret"
