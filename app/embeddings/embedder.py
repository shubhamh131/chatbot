import functools
from typing import Any

@functools.lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return model


def embed_text(text: str) -> list[float]:
    if not isinstance(text, str):
        raise TypeError(f"expected string got {type(text).__name__}")
    if not text.strip():
        raise ValueError("Input string cannot be empty or whitespace-only")

    model = _get_model()
    embeddings = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings.tolist()


def embed_documents(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(chunks, list):
        raise TypeError(
            f"Expected a list of chunk dictionaries, got {type(chunks).__name__}"
        )
    if not chunks:
        raise ValueError("Chunks list cannot be empty")

    texts: list[str] = []
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise TypeError(f"Chunk at index {index} must be a dictionary")

        text = chunk.get("text")
        if not isinstance(text, str):
            raise TypeError(f"Chunk at index {index} must contain string text")
        if not text.strip():
            raise ValueError(f"Chunk at index {index} cannot contain empty text")

        metadata = chunk.get("metadata", {})
        if not isinstance(metadata, dict):
            raise TypeError(f"Chunk metadata at index {index} must be a dictionary")
        texts.append(text)

    model = _get_model()
    embeddings = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True, batch_size=32
    ).tolist()
    embedded_chunks = [
        {
            "text": text,
            "metadata": chunk.get("metadata", {}),
            "embedding": embedding,
        }
        for chunk, text, embedding in zip(chunks, texts, embeddings, strict=True)
    ]
    return embedded_chunks
