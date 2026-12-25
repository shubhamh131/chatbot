"""Split loader document records into overlapping text chunks."""

from typing import Any


def _recursive_split(text: str, chunk_size: int) -> list[str]:
    """Split at progressively smaller separators until pieces fit."""
    separators = ["\n\n", "\n", " ", ""]

    def split_level(value: str, level: int) -> list[str]:
        if len(value) <= chunk_size:
            return [value] if value else []

        separator = separators[level]
        if not separator:
            return [value[i : i + chunk_size] for i in range(0, len(value), chunk_size)]

        pieces = value.split(separator)
        result: list[str] = []
        for index, piece in enumerate(pieces):
            # Reinsert the separator between pieces so text remains readable.
            if index < len(pieces) - 1:
                piece += separator
            if len(piece) > chunk_size and level + 1 < len(separators):
                result.extend(split_level(piece, level + 1))
            elif piece:
                result.append(piece)
        return result

    return split_level(text, 0)


def _with_overlap(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Pack recursive pieces into bounded chunks with character overlap."""
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        if len(current) + len(piece) <= chunk_size:
            current += piece
            continue

        if current:
            chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        # A single recursively split piece can still be larger than the
        # remaining capacity after overlap; split it into safe windows.
        available = chunk_size - len(tail)
        if len(piece) > available:
            current = tail
            while piece:
                take = chunk_size - len(current)
                current += piece[:take]
                piece = piece[take:]
                if len(current) == chunk_size:
                    chunks.append(current)
                    current = current[-overlap:] if overlap else ""
        else:
            current = tail + piece

    if current:
        chunks.append(current)
    return chunks


def chunk_documents(
    documents: dict[str, Any] | list[dict[str, Any]],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, Any]]:
    """Split one or more ``load_document`` records into consistent chunks.

    Loader records have a ``text`` field and a ``metadata`` dictionary. PDF
    loaders return a list (one record per page); text loaders return one dict.
    Chunks prefer paragraph, line, and word boundaries, then fall back to
    character splits. Each chunk retains its input record's metadata.
    """
    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(overlap, int) or isinstance(overlap, bool) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    records = documents if isinstance(documents, list) else [documents]
    chunks: list[dict[str, Any]] = []

    for document in records:
        if not isinstance(document, dict):
            raise TypeError("Each document must be a dictionary")
        text = document.get("text")
        metadata = document.get("metadata", {})
        if not isinstance(text, str):
            raise ValueError("Each document must contain text as a string")
        if not isinstance(metadata, dict):
            raise ValueError("Document metadata must be a dictionary")

        pieces = _recursive_split(text, chunk_size)
        for chunk_index, chunk_text in enumerate(
            _with_overlap(pieces, chunk_size, overlap)
        ):
            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {**metadata, "chunk_index": chunk_index},
                }
            )

    return chunks
