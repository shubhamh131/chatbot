import numpy as np


def cosine_similarity(
    query_embeding: list[float] | np.ndarray,
    doc_embeddings: list[float] | np.ndarray,
) -> float:
    if not isinstance(query_embeding, (list, np.ndarray)):
        raise TypeError(
            f"Expected a list or NumPy array, got {type(query_embeding).__name__}"
        )
    if not isinstance(doc_embeddings, (list, np.ndarray)):
        raise TypeError(
            f"Expected a list or NumPy array, got {type(doc_embeddings).__name__}"
        )

    query = np.asarray(query_embeding)
    document = np.asarray(doc_embeddings)
    if query.size == 0 or document.size == 0:
        raise ValueError("embeddings cannot be empty.")
    if query.shape != document.shape:
        raise ValueError("query and document embeddings must have the same dimensions.")
    if np.linalg.norm(query) == 0 or np.linalg.norm(document) == 0:
        raise ValueError("Vectors must not have zero magnitude.")

    return float(
        np.dot(query, document) / (np.linalg.norm(query) * np.linalg.norm(document))
    )


def search_chunks(
    user_query: str, chunks: list[dict[str, object]], top_k: int = 3
) -> list[dict[str, object]]:
    if not isinstance(user_query, str):
        raise TypeError(f"user_query must be a string, got {type(user_query).__name__}")
    if not user_query.strip():
        raise ValueError("user_query cannot be empty or whitespace-only")
    if not isinstance(chunks, list):
        raise TypeError(f"chunks must be a list, got {type(chunks).__name__}")
    if not chunks:
        raise ValueError("chunks cannot be empty")
    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    from app.embeddings.embedder import embed_text

    user_embed = embed_text(user_query)
    scored_chunks: list[dict[str, object]] = []
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise TypeError(f"chunk at index {index} must be a dictionary")
        if "embedding" not in chunk:
            raise ValueError(f"chunk at index {index} is missing an embedding")
        try:
            score = cosine_similarity(user_embed, chunk["embedding"])
        except (TypeError, ValueError) as exc:
            raise type(exc)(
                f"invalid embedding in chunk at index {index}: {exc}"
            ) from exc
        scored_chunk = dict(chunk)
        scored_chunk["similarity_score"] = score
        scored_chunks.append(scored_chunk)

    scored_chunks.sort(key=lambda chunk: chunk["similarity_score"], reverse=True)
    return scored_chunks[:top_k]
