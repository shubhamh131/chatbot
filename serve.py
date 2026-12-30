import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, session

from app.intent.intent_router import IntentRouter
from app.rag.pipeline import run_indexing_pipeline, run_query_pipeline


BASE_DIR = Path(__file__).resolve().parent
INTENTS_PATH = BASE_DIR / "intents.json"
DOCUMENT_PATH = BASE_DIR / "data/documents/college_information_dummy.pdf"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(BASE_DIR / "chatbot.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24))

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
        {"response": message, "timestamp": random.random(), "status": "success"}
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/get_response", methods=["POST"])
def chatbot_response():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "message" not in data:
        return jsonify({"error": "Missing 'message' field in request"}), 400

    user_message = data["message"]
    if not isinstance(user_message, str):
        return jsonify({"error": "Message must be a string"}), 400
    if not user_message.strip():
        return _success_response("Please type something so I can help you!")
    if len(user_message) > 500:
        return _success_response(
            "Your message is too long. Please keep it under 500 characters."
        )

    try:
        if intent_router is not None:
            intent_match = intent_router.route(user_message)
            if intent_match is not None:
                _, predefined_response = intent_match
                return _success_response(predefined_response)

        if embedded_chunks is None:
            return (
                jsonify(
                    {
                        "response": "Institute information search is temporarily unavailable. Please try again later.",
                        "status": "error",
                    }
                ),
                503,
            )

        response_text = run_query_pipeline(user_message, embedded_chunks)
        return _success_response(response_text)
    except Exception:
        logger.exception("Chat request processing failed.")
        return (
            jsonify(
                {
                    "response": "I'm sorry, I encountered an error. Please try again.",
                    "status": "error",
                }
            ),
            500,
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
    ready = intent_router_ready and intent_data_ready and rag_ready
    return jsonify(
        {
            "status": "ok" if ready else "unavailable",
            "ready": ready,
            "flask": "ok",
            "intent_router_ready": intent_router_ready,
            "intent_data_ready": intent_data_ready,
            "rag_indexing_ready": rag_ready,
            "indexed_chunks": len(embedded_chunks) if embedded_chunks else 0,
        }
    ), 200 if ready else 503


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
