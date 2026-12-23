from dataclasses import dataclass


@dataclass(frozen=True)
class IntentMatch:
    tag: str
    score: float
    pattern: str


class SentenceIntentMatcher:
    def __init__(self, intents, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.intents = intents
        self.model_name = model_name
        self._embeddings = None

        self._model = None
        self._patterns = []
        self._tags = []
        for intent in intents.get("intents", []):
            tag = intent.get("tag")
            for pattern in intent.get("patterns", []):
                if not tag or not isinstance(pattern, str) or not pattern.strip():
                    continue
                self._patterns.append(pattern)
                self._tags.append(tag)

        if not self._patterns:
            raise ValueError("No valid intent patterns were provided.")

    def _ensure_encoded(self):
        if self._embeddings is not None:
            return

        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)
        self._embeddings = self._model.encode(
            self._patterns, convert_to_tensor=True, normalize_embeddings=True
        )

    def match(self, message):
        if not isinstance(message, str) or not message.strip():
            return None
        self._ensure_encoded()
        query = self._model.encode(
            message.strip(), convert_to_tensor=True, normalize_embeddings=True
        )
        from sentence_transformers import util

        scores = util.cos_sim(query, self._embeddings)[0]
        best_index = int(scores.argmax().item())
        best_score = float(scores[best_index].item())
        return IntentMatch(
            tag=self._tags[best_index],
            score=best_score,
            pattern=self._patterns[best_index],
        )

