from app.rag import pipeline


def test_query_pipeline_builds_faiss_index_once_and_reuses_it(monkeypatch):
    chunks = [
        {
            "text": "Admissions details",
            "embedding": [1.0, 0.0],
            "metadata": {"source": "guide.pdf", "page": 3},
        }
    ]
    built_indexes = []
    searched_indexes = []
    fake_index = object()

    def fake_build(chunks_arg):
        built_indexes.append(chunks_arg)
        return fake_index

    def fake_search(query_embedding, index, embedded_chunks, top_k):
        searched_indexes.append(index)
        return [dict(embedded_chunks[0])]

    monkeypatch.setattr(pipeline, "_faiss_index", None)
    monkeypatch.setattr(pipeline, "_faiss_index_chunks", None)
    monkeypatch.setattr(pipeline, "build_faiss_index", fake_build)
    monkeypatch.setattr(pipeline, "search_faiss_index", fake_search)
    monkeypatch.setattr("app.embeddings.embedder.embed_text", lambda query: [1.0, 0.0])
    monkeypatch.setattr(pipeline, "generate_response", lambda prompt: "Answer [1]")

    first = pipeline.run_query_pipeline("Question one", chunks)
    second = pipeline.run_query_pipeline("Question two", chunks)

    assert len(built_indexes) == 1
    assert searched_indexes == [fake_index, fake_index]
    assert first["answer"] == second["answer"] == "Answer [1]"
    assert first["sources"] == [{"id": 1, "source": "guide.pdf", "page": 3}]
