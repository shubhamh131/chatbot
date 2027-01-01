from functools import lru_cache
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    GroqError,
    RateLimitError,
)

SYSTEM_PROMPT = """
You are a professional document-based AI assistant.

Rules:
- Answer the user's question using only the provided document context.
- Understand the user's intent and provide a direct, relevant answer.
- Do not simply copy entire sections from the document unless explicitly requested.
- When asked to summarise, rewrite the information concisely in your own words.
- Preserve important facts, skills, qualifications, and achievements.
- Never invent or assume information that is not present in the context.
- If the context does not contain enough information to answer, reply: "I don't have prior knowledge about that query."
- When the context includes [Source N: ...] labels, cite factual claims with the matching [N] marker. Do not invent or change citation numbers.
"""

DEFAULT_MODEL = "openai/gpt-oss-20b"
PROJECT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
LEGACY_ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
load_dotenv(PROJECT_ENV_FILE, override=False)
load_dotenv(LEGACY_ENV_FILE, override=False)


@lru_cache(maxsize=1)
def _get_client(api_key: str) -> Groq:
    return Groq(api_key=api_key, timeout=30.0, max_retries=2)


def _get_configuration() -> tuple[str, str]:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY must be set to a non-empty value")

    model = os.environ.get("GROQ_MODEL")
    if model is None:
        model = DEFAULT_MODEL
    elif not model.strip():
        raise ValueError("GROQ_MODEL cannot be empty or whitespace-only")

    return api_key, model.strip()


def validate_api_response(response: object) -> str:
    choices = getattr(response, "choices", None)
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("Groq returned a response without choices")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        raise RuntimeError("Groq returned a response with invalid content")
    if not content.strip():
        raise RuntimeError("Groq returned an empty response")

    return content.strip()


def generate_response(prompt: str) -> str:
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    if not prompt.strip():
        raise ValueError("prompt cannot be empty or whitespace-only")

    api_key, model = _get_configuration()
    try:
        response = _get_client(api_key).chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
    except AuthenticationError:
        raise RuntimeError("Groq authentication failed; check GROQ_API_KEY") from None
    except RateLimitError:
        raise RuntimeError("Groq rate limit reached; try again later") from None
    except APITimeoutError:
        raise RuntimeError("Groq request timed out") from None
    except APIConnectionError:
        raise RuntimeError("Could not connect to Groq") from None
    except APIStatusError as exc:
        raise RuntimeError(
            f"Groq request failed with status {exc.status_code}"
        ) from None
    except GroqError:
        raise RuntimeError("Groq request failed") from None

    return validate_api_response(response)
