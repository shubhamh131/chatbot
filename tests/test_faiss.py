import numpy as np
import pytest

from app.retrieval.faiss_store import build_faiss_index, search_faiss_index


def test_faiss_index_returns_nearest_chunks_and_keeps_metadata():
    chunks = [
        {
            "text": "Admission information",
            "embedding": [1.0, 0.0],
            "metadata": {"source": "guide.pdf", "page": 2},
        },
        {
            "text": "Sports information",
            "embedding": [0.0, 1.0],
            "metadata": {"source": "guide.pdf", "page": 8},
        },
    ]

    index = build_faiss_index(chunks)
    results = search_faiss_index([1.0, 0.0], index, chunks, top_k=1)

    assert len(results) == 1
    assert results[0]["text"] == "Admission information"
    assert results[0]["metadata"] == {"source": "guide.pdf", "page": 2}
    assert results[0]["similarity_score"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "chunks",
    [
        [],
        [{"text": "missing embedding"}],
        [{"text": "zero vector", "embedding": [0.0, 0.0]}],
        [{"text": "bad vector", "embedding": [np.nan, 1.0]}],
    ],
)
def test_faiss_index_rejects_invalid_chunks(chunks):
    with pytest.raises((TypeError, ValueError)):
        build_faiss_index(chunks)


def test_faiss_search_rejects_dimension_mismatch():
    chunks = [{"text": "text", "embedding": [1.0, 0.0]}]
    index = build_faiss_index(chunks)

    with pytest.raises(ValueError, match="dimension"):
        search_faiss_index([1.0, 0.0, 0.0], index, chunks)
