import random
import re
import unicodedata
from typing import Any


def normalize_text(text: str) -> str:
    """Normalize case, Unicode variants, punctuation, and whitespace."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = unicodedata.normalize("NFKC", text).casefold().strip()
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    return " ".join(normalized.split())


def _pattern_matches(message: str, pattern: str) -> bool:
    normalized_pattern = normalize_text(pattern)
    if not normalized_pattern:
        return False
    return message == normalized_pattern


def route_intent(
    message: str, intent_data: dict[str, Any]
) -> tuple[str, str] | None:
    """Return a conversational intent tag and response, or None for RAG."""
    normalized_message = normalize_text(message)
    if not normalized_message:
        return None
    if not isinstance(intent_data, dict):
        raise TypeError("intent_data must be a dictionary")

    intent_list = intent_data.get("intents")
    if not isinstance(intent_list, list):
        raise ValueError("intent_data must contain an intents list")

    for intent in intent_list:
        if not isinstance(intent, dict):
            continue
        tag = intent.get("tag")
        patterns = intent.get("patterns")
        responses = intent.get("responses")
        if (
            not isinstance(tag, str)
            or not isinstance(patterns, list)
            or not isinstance(responses, list)
        ):
            continue
        valid_responses = [
            response
            for response in responses
            if isinstance(response, str) and response.strip()
        ]
        if not valid_responses:
            continue

        if any(
            isinstance(pattern, str)
            and _pattern_matches(normalized_message, pattern)
            for pattern in patterns
        ):
            return tag, random.choice(valid_responses)

    return None


class IntentRouter:
    """Small reusable router backed by the loaded conversational intents."""

    def __init__(self, intent_data: dict[str, Any]):
        if not isinstance(intent_data, dict):
            raise TypeError("intent_data must be a dictionary")
        if not isinstance(intent_data.get("intents"), list):
            raise ValueError("intent_data must contain an intents list")
        self._intent_data = intent_data

    def route(self, message: str) -> tuple[str, str] | None:
        return route_intent(message, self._intent_data)
