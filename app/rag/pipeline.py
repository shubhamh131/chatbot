from pathlib import Path

from app.ingestion.loaders import load_document
from app.ingestion.chunking import chunk_documents
from app.retrieval.faiss_store import build_faiss_index, search_faiss_index
from app.retrieval.context_builder import build_context
from app.retrieval.prompt_builder import build_prompt
from app.generation.llm import generate_response

DEFAULT_FILE_PATH = (
    Path(__file__).resolve().parents[2] / "data/documents/college_information_dummy.pdf"
)
_faiss_index = None
_faiss_index_chunks: list[dict] | None = None


def run_indexing_pipeline(
    file_path: str | Path = DEFAULT_FILE_PATH,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[dict]:
    """Load a document, chunk it, and return its embedded chunks in memory."""
    if not isinstance(file_path, (str, Path)):
        raise TypeError(
            f"file_path must be a string or Path, got {type(file_path).__name__}"
        )
    if isinstance(file_path, str) and not file_path.strip():
        raise ValueError("file_path cannot be empty or whitespace-only")

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")
    if path.suffix.lower() not in {".pdf", ".txt"}:
        raise ValueError("file_path must point to a PDF or TXT file")

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise TypeError("overlap must be an integer")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    documents = load_document(path)
    if not documents:
        raise ValueError(f"Document contains no readable content: {path}")

    chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError(f"Document produced no text chunks: {path}")

    from app.embeddings.embedder import embed_documents

    embedded_chunks = embed_documents(chunks)
    global _faiss_index, _faiss_index_chunks
    _faiss_index = build_faiss_index(embedded_chunks)
    _faiss_index_chunks = embedded_chunks
    return embedded_chunks


def run_query_pipeline(
    user_query: str, embedded_chunks: list[dict], top_k: int = 3
) -> dict[str, object]:
    if not isinstance(user_query, str):
        raise TypeError(f"user_query must be a string, got {type(user_query).__name__}")
    if not user_query.strip():
        raise ValueError("user_query cannot be empty or whitespace-only")

    if not isinstance(embedded_chunks, list):
        raise TypeError(
            f"embedded_chunks must be a list, got {type(embedded_chunks).__name__}"
        )
    if not embedded_chunks:
        raise ValueError("embedded_chunks cannot be empty")

    for index, chunk in enumerate(embedded_chunks):
        if not isinstance(chunk, dict):
            raise TypeError(f"chunk at index {index} must be a dictionary")
        if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
            raise ValueError(f"chunk at index {index} has invalid text")
        if "embedding" not in chunk:
            raise ValueError(f"chunk at index {index} is missing an embedding")
        embedding = chunk["embedding"]
        if not isinstance(embedding, list):
            raise TypeError(f"embedding at chunk index {index} must be a list")
        if not embedding:
            raise ValueError(f"embedding at chunk index {index} cannot be empty")

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    global _faiss_index, _faiss_index_chunks
    if _faiss_index is None or _faiss_index_chunks is not embedded_chunks:
        _faiss_index = build_faiss_index(embedded_chunks)
        _faiss_index_chunks = embedded_chunks

    from app.embeddings.embedder import embed_text

    query_embedding = embed_text(user_query)
    chunks = search_faiss_index(
        query_embedding=query_embedding,
        index=_faiss_index,
        embedded_chunks=embedded_chunks,
        top_k=top_k,
    )
    context = build_context(chunks)
    prompt = build_prompt(user_query, context)
    response = generate_response(prompt=prompt)
    sources = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        source = metadata.get("source")
        source_name = Path(source).name if isinstance(source, str) else "Unknown source"
        citation: dict[str, object] = {"id": index, "source": source_name}
        if metadata.get("page") is not None:
            citation["page"] = metadata["page"]
        if metadata.get("chunk_index") is not None:
            citation["chunk_index"] = metadata["chunk_index"]
        sources.append(citation)

    return {"answer": response, "sources": sources}


if __name__ == "__main__":
    indexed_chunks = run_indexing_pipeline()
    print("RAG assistant ready. Ask a question, or type 'quit' to stop.")

    while True:
        try:
            user_query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if user_query.lower() in {"quit", "exit"}:
            print("Goodbye.")
            break
        if not user_query:
            print("Please enter a question.")
            continue

        try:
            result = run_query_pipeline(user_query, indexed_chunks, top_k=3)
        except (TypeError, ValueError, RuntimeError) as exc:
            print(f"Error: {exc}")
            continue

        print(f"Assistant: {result['answer']}")
