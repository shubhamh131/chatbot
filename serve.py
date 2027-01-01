import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, session

from app.intent.intent_router import IntentRouter
from app.rag.pipeline import run_indexing_pipeline, run_query_pipeline


BASE_DIR = Path(__file__).resolve().parent
INTENTS_PATH = BASE_DIR / "intents.json"
configured_document_path = Path(
    os.environ.get("DOCUMENT_PATH", "data/documents/college_information_dummy.pdf")
)
DOCUMENT_PATH = (
    configured_document_path
    if configured_document_path.is_absolute()
    else BASE_DIR / configured_document_path
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static", template_folder="templates")
APP_ENV = os.environ.get("APP_ENV", "development").strip().lower()


def _get_secret_key(app_env: str) -> str:
    secret_key = os.environ.get("SECRET_KEY", "").strip()
    if secret_key:
        return secret_key
    if app_env == "production":
        raise RuntimeError("SECRET_KEY must be set when APP_ENV=production")

    logger.warning("SECRET_KEY is unset; using an ephemeral development key.")
    return os.urandom(32).hex()


app.secret_key = _get_secret_key(APP_ENV)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=APP_ENV == "production",
)

intents: dict[str, Any] = {"intents": []}
intent_router: IntentRouter | None = None
embedded_chunks: list[dict[str, Any]] | None = None


def initialize_components() -> None:
    """Load conversational intents and index the RAG document once at startup."""
    global intents, intent_router, embedded_chunks

    try:
        with INTENTS_PATH.open("r", encoding="utf-8") as intent_file:
            loaded_intents = json.load(intent_file)
        intent_router = IntentRouter(loaded_intents)
        intents = loaded_intents
        logger.info("Loaded %s conversational intents.", len(intents["intents"]))
    except Exception:
        intents = {"intents": []}
        intent_router = None
        logger.exception("Could not load conversational intents.")

    try:
        embedded_chunks = run_indexing_pipeline(DOCUMENT_PATH)
        if not embedded_chunks:
            raise ValueError("Indexing produced no embedded chunks")
        logger.info("Indexed %s document chunks.", len(embedded_chunks))
    except Exception:
        embedded_chunks = None
        logger.exception("RAG indexing is unavailable.")


initialize_components()


def _success_response(message: str):
    return jsonify(
        {"response": message, "timestamp": time.time(), "status": "success"}
    )


def _error_response(message: str, status_code: int):
    return (
        jsonify(
            {"response": message, "timestamp": time.time(), "status": "error"}
        ),
        status_code,
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/get_response", methods=["POST"])
def chatbot_response():
    if not request.is_json:
        return _error_response("Request must be JSON", 400)

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "message" not in data:
        return _error_response("Missing 'message' field in request", 400)

    user_message = data["message"]
    if not isinstance(user_message, str):
        return _error_response("Message must be a string", 400)
    if not user_message.strip():
        return _error_response("Please type something so I can help you!", 400)
    if len(user_message) > 500:
        return _error_response(
            "Your message is too long. Please keep it under 500 characters.", 413
        )

    try:
        if intent_router is not None:
            intent_match = intent_router.route(user_message)
            if intent_match is not None:
                _, predefined_response = intent_match
                return _success_response(predefined_response)

        if embedded_chunks is None:
            return _error_response(
                "Institute information search is temporarily unavailable. Please try again later.",
                503,
            )

        result = run_query_pipeline(user_message, embedded_chunks)
        if isinstance(result, str):
            answer = result
            sources = []
        elif isinstance(result, dict) and isinstance(result.get("answer"), str):
            answer = result["answer"]
            sources = result.get("sources", [])
        else:
            raise RuntimeError("RAG pipeline returned an invalid result")
        response = jsonify(
            {
                "response": answer,
                "sources": sources,
                "timestamp": time.time(),
                "status": "success",
            }
        )
        return response
    except Exception:
        logger.exception("Chat request processing failed.")
        return _error_response(
            "I'm sorry, I encountered an error. Please try again.", 500
        )


@app.route("/reset", methods=["POST"])
def reset_conversation():
    session.clear()
    return jsonify({"status": "success", "message": "Conversation reset"})


@app.route("/health", methods=["GET"])
def health_check():
    intent_router_ready = intent_router is not None
    intent_data_ready = bool(intents.get("intents"))
    rag_ready = bool(embedded_chunks)
    components_ready = [intent_router_ready, intent_data_ready, rag_ready]
    if all(components_ready):
        status = "healthy"
        status_code = 200
    elif any(components_ready):
        status = "degraded"
        status_code = 200
    else:
        status = "unavailable"
        status_code = 503

    return jsonify(
        {
            "status": status,
            "ready": status == "healthy",
            "components": {
                "flask": "healthy",
                "intent_router": "healthy" if intent_router_ready else "unavailable",
                "intent_data": "healthy" if intent_data_ready else "unavailable",
                "rag_index": "healthy" if rag_ready else "unavailable",
            },
            "indexed_chunks": len(embedded_chunks) if embedded_chunks else 0,
        }
    ), status_code


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    logger.error("Unhandled Flask server error.")
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() == "true"
    host = os.environ.get("HOST", "0.0.0.0")
    logger.info("Starting Flask app on %s:%s (debug=%s)", host, port, debug_mode)
    app.run(host=host, port=port, debug=debug_mode)
