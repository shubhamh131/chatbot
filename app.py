from flask import Flask, render_template, request, jsonify, session
import json
import random
import os
import logging
import sys
from pathlib import Path
from sentence_intent import SentenceIntentMatcher

# Configure logging with better formatting
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("chatbot.log"), logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Global variables for model and data
intents = {"intents": []}
matcher = None


# def initialize_nltk():
#     """Download and initialize NLTK data with better error handling."""
#     try:
#         import ssl

#         try:
#             _create_unverified_https_context = ssl._create_unverified_context
#         except AttributeError:
#             pass
#         else:
#             ssl._create_default_https_context = _create_unverified_https_context

#         nltk.download("punkt", quiet=True)
#         nltk.download("wordnet", quiet=True)
#         nltk.download("omw-1.4", quiet=True)  # Additional wordnet data
#         logger.info("NLTK data downloaded successfully")
#         return True
#     except Exception as e:
#         logger.error(f"Failed to download NLTK data: {str(e)}")
#         return False


def load_model_and_data():
    """Load all required model files with comprehensive error handling."""
    global model, words, classes, intents, matcher

    try:
        if not Path("intents.json").exists():
            logger.error("Missing required file: intents.json")
            return False

        # Load intents with proper encoding
        try:
            with open("intents.json", "r", encoding="utf-8") as f:
                intents = json.load(f)
            logger.info(f"Loaded {len(intents.get('intents', []))} intents")
        except UnicodeDecodeError as e:
            logger.error(f"Encoding error in intents.json: {str(e)}")
            # Try with different encodings
            for encoding in ["latin-1", "cp1252", "iso-8859-1"]:
                try:
                    with open("intents.json", "r", encoding=encoding) as f:
                        intents = json.load(f)
                    logger.info(f"Successfully loaded intents with {encoding} encoding")
                    break
                except:
                    continue
            else:
                logger.error("Could not load intents.json with any encoding")
                return False
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in intents.json: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Failed to load intents.json: {str(e)}")
            return False
        matcher = SentenceIntentMatcher(intents)

        logger.info("All model files loaded successfully!")
        return True

    except Exception as e:
        logger.error(f"Unexpected error loading model and data: {str(e)}")
        return False


# Initialize components
logger.info("Starting chatbot initialization...")

# Load model and data
data_success = load_model_and_data()

if not data_success:
    logger.warning(
        "Some components failed to initialize. Chatbot may not work properly."
    )

# Create Flask app
app = Flask(__name__, static_folder="static")
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24))


def get_response(user_input):
    """Predict intent and return corresponding response with improved error handling."""
    if matcher is None:
        return "Chatbot is not ready. Please try again later."
    match = matcher.match(user_input)
    if match is None:
        return "Sorry, I couldn't understand that."
    tag = match.tag
    confidence = match.score
    if confidence < 0.5:
        return "Sorry, I couldn't understand that."
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            responses = intent["responses"]
            response = random.choice(responses)
            return response
    return "Sorry, I couldn't find a response for that."


@app.route("/")
def home():
    """Render chatbot HTML page."""
    try:
        return render_template("index.html")
    except Exception as e:
        logger.error(f"Error rendering home page: {str(e)}")
        return f"Error loading chatbot interface: {str(e)}", 500


@app.route("/get_response", methods=["POST"])
def chatbot_response():
    """Handle user input and return chatbot response with comprehensive error handling."""
    try:
        # Validate request
        if not request.is_json:
            return jsonify({"error": "Request must be JSON"}), 400

        data = request.get_json()
        if not data or "message" not in data:
            return jsonify({"error": "Missing 'message' field in request"}), 400

        user_message = data["message"]

        # Validate message
        if not isinstance(user_message, str):
            return jsonify({"error": "Message must be a string"}), 400

        if len(user_message.strip()) == 0:
            return jsonify({"response": "Please type something so I can help you!"})

        if len(user_message) > 500:  # Prevent very long inputs
            return jsonify(
                {
                    "response": "Your message is too long. Please keep it under 500 characters."
                }
            )

        # Get context
        current_context = session.get("context", "")

        # Log interaction
        logger.info(f"User: '{user_message}' | Context: '{current_context}'")

        # Get response
        response = get_response(user_message)

        # Return successful response
        return jsonify(
            {
                "response": response,
                "timestamp": random.random(),  # Prevent caching
                "status": "success",
            }
        )

    except Exception as e:
        logger.error(f"Error in chatbot_response: {str(e)}")
        return jsonify(
            {
                "response": "I'm sorry, I encountered an error. Please try again.",
                "status": "error",
            }
        ), 500


@app.route("/reset", methods=["POST"])
def reset_conversation():
    """Reset conversation context."""
    try:
        session.clear()
        logger.info("Conversation context reset")
        return jsonify({"status": "success", "message": "Conversation reset"})
    except Exception as e:
        logger.error(f"Error resetting conversation: {str(e)}")
        return jsonify({"status": "error", "message": "Failed to reset"}), 500


@app.route("/health", methods=["GET"])
def health_check():
    """Comprehensive health check endpoint."""
    try:
        health_status = {
            "status": "ok",
            "matcher_loaded": matcher is not None,
            "intents_loaded": len(intents.get("intents", [])) > 0,
            # "lemmatizer_ready": lemmatizer is not None,
            "components": {
                "tensorflow": model is not None,
                # "nltk": lemmatizer is not None,
                "data_files": len(words) > 0 and len(classes) > 0,
                "intents": len(intents.get("intents", [])) > 0,
            },
        }

        # Determine overall health
        all_ready = all(
            [
                health_status["model_loaded"],
                health_status["words_loaded"],
                health_status["classes_loaded"],
                health_status["intents_loaded"],
                health_status["lemmatizer_ready"],
            ]
        )

        health_status["ready"] = all_ready
        status_code = 200 if all_ready else 503

        return jsonify(health_status), status_code

    except Exception as e:
        logger.error(f"Error in health check: {str(e)}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({"error": "Internal server error"}), 500


# Run Flask app
if __name__ == "__main__":
    # Configuration from environment variables
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() == "true"
    host = os.environ.get("HOST", "0.0.0.0")

    logger.info(f"Starting Flask app on {host}:{port} (debug={debug_mode})")

    # Final health check before stasrting
    if matcher is not None and intents.get("intents"):
        logger.info("✅ Chatbot is ready to serve requests!")
    else:
        logger.warning(
            "⚠️  Chatbot may not work properly - some components failed to load"
        )

    try:
        app.run(host=host, port=port, debug=debug_mode)
    except Exception as e:
        logger.error(f"Failed to start Flask app: {str(e)}")
        sys.exit(1)
