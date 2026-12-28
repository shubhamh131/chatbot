def build_context(retrieved_chunks: list[dict]) -> str:
    if not isinstance(retrieved_chunks, list):
        raise TypeError("retrieved_chunks must be a list")

    if not retrieved_chunks:
        raise ValueError("retrieved_chunks cannot be empty")

    for index, chunk in enumerate(retrieved_chunks):
        if not isinstance(chunk, dict):
            raise TypeError(f"Chunk at index {index} must be a dictionary")

        if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
            raise ValueError(f"Chunk at index {index} has invalid text")

    top_chunks = [chunk["text"] for chunk in retrieved_chunks]
    return "\n\n".join(top_chunks)
