from app.retrieval.context_builder import build_context


def test_build_context_includes_source_labels_and_chunk_text():
    chunks = [
        {
            "text": "Admission details are listed here.",
            "metadata": {
                "source": "/private/docs/college-guide.pdf",
                "page": 4,
                "chunk_index": 2,
            },
        },
        {"text": "A second passage.", "metadata": {"source": "notes.txt"}},
    ]

    context = build_context(chunks)

    assert "[Source 1: college-guide.pdf, page 4]" in context
    assert "[Source 2: notes.txt]" in context
    assert "Admission details are listed here." in context
    assert "A second passage." in context
