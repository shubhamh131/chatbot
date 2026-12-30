import json
from pathlib import Path

import pytest

from app.intent.intent_router import normalize_text, route_intent


@pytest.fixture(scope="module")
def intent_data():
    path = Path(__file__).resolve().parents[1] / "intents.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("message", "expected_tag"),
    [
        ("Hi!", "greeting"),
        ("  GOOD morning!!! ", "greeting"),
        ("Hey there...", "greeting"),
        ("Thanks so much!", "gratitude"),
        ("Thank you.", "gratitude"),
        ("Bye!", "goodbye"),
        ("See you later.", "goodbye"),
        ("Who are you?", "bot_identity"),
        ("What's your name?", "bot_identity"),
        ("What can you do?", "bot_capabilities"),
        ("How can you help?", "bot_capabilities"),
        ("Help me use this chatbot", "help"),
    ],
)
def test_routes_supported_conversational_variations(intent_data, message, expected_tag):
    result = route_intent(message, intent_data)

    assert result is not None
    tag, response = result
    assert tag == expected_tag
    assert isinstance(response, str) and response


@pytest.mark.parametrize(
    "message",
    [
        "What is the history of the institute?",
        "What are the admission requirements?",
        "Tell me about the campus facilities.",
        "Tell me a joke.",
        "This is a high priority question.",
    ],
)
def test_unknown_or_factual_questions_are_left_for_rag(intent_data, message):
    assert route_intent(message, intent_data) is None


def test_normalization_ignores_case_punctuation_and_extra_whitespace():
    assert normalize_text("  GOOD morning!!! ") == "good morning"


def test_history_does_not_false_match_hi(intent_data):
    assert route_intent("Tell me about the institute history", intent_data) is None


def test_non_string_message_is_rejected(intent_data):
    with pytest.raises(TypeError, match="text must be a string"):
        route_intent(None, intent_data)
