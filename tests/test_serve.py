import json
from pathlib import Path

import pytest

from app.intent.intent_router import IntentRouter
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


def test_empty_and_overlong_messages_keep_existing_validation(client):
    empty = client.post("/get_response", json={"message": "  "}).get_json()
    too_long = client.post("/get_response", json={"message": "x" * 501}).get_json()

    assert "type something" in empty["response"]
    assert "too long" in too_long["response"]


def test_health_reports_current_readiness(client, monkeypatch):
    monkeypatch.setattr(serve, "embedded_chunks", [{"text": "chunk"}])
    response = client.get("/health")
    body = response.get_json()

    assert response.status_code == 200
    assert body["intent_router_ready"] is True
    assert body["intent_data_ready"] is True
    assert body["rag_indexing_ready"] is True
    assert body["indexed_chunks"] == 1
