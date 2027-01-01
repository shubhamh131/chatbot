from pathlib import Path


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

    top_chunks = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        source = metadata.get("source", "Unknown source")
        source_name = Path(source).name if isinstance(source, str) else "Unknown source"
        citation = f"[Source {index}: {source_name}"
        if metadata.get("page") is not None:
            citation += f", page {metadata['page']}"
        citation += "]"
        top_chunks.append(f"{citation}\n{chunk['text']}")

    return "\n\n".join(top_chunks)
