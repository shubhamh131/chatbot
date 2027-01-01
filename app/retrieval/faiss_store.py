import faiss
import numpy as np


def build_faiss_index(embedded_chunks: list):
    if not isinstance(embedded_chunks, list):
        raise TypeError("embedded_chunks must be a list")

    if not embedded_chunks:
        raise ValueError("embedded_chunks cannot be empty")

    for chunk in embedded_chunks:
        if not isinstance(chunk, dict) or "embedding" not in chunk:
            raise ValueError("Each chunk must contain an embedding")

    matrix = np.asarray(
        [chunk["embedding"] for chunk in embedded_chunks], dtype=np.float32
    )

    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("Embeddings must form a valid 2D matrix")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Embeddings contain NaN or Infinity values")

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Cannot normalize zero vectors")

    normalized_matrix = matrix / norms

    dimension = normalized_matrix.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(normalized_matrix)

    if index.ntotal != len(embedded_chunks):
        raise RuntimeError("FAISS index size does not match chunk count")

    return index


def search_faiss_index(query_embedding, index, embedded_chunks: list, top_k: int = 3):
    if not isinstance(embedded_chunks, list):
        raise TypeError("embedded_chunks must be a list")

    if index is None or index.ntotal == 0:
        raise ValueError("FAISS index is empty")

    if len(embedded_chunks) != index.ntotal:
        raise ValueError("Chunk count does not match FAISS index size")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    query_vector = np.asarray(query_embedding, dtype=np.float32)

    if query_vector.ndim != 1:
        raise ValueError("Query embedding must be a 1D vector")

    if query_vector.shape[0] != index.d:
        raise ValueError("Query embedding dimension does not match FAISS index")

    if not np.all(np.isfinite(query_vector)):
        raise ValueError("Query embedding contains NaN or Infinity values")

    norm = np.linalg.norm(query_vector)

    if norm == 0:
        raise ValueError("Cannot normalize a zero query vector")

    query_vector = (query_vector / norm).reshape(1, -1)

    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_vector, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        chunk = embedded_chunks[int(idx)].copy()
        chunk["similarity_score"] = float(score)

        results.append(chunk)

    return results
