import pytest

from app.embeddings import embedder


class FakeEmbeddings:
    def tolist(self):
        return [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]][: self.count]

    def __init__(self, count):
        self.count = count


class FakeModel:
    def __init__(self):
        self.encoded_texts = None

    def encode(self, texts, **kwargs):
        self.encoded_texts = texts
        return FakeEmbeddings(len(texts))


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(embedder, "_get_model", lambda: model)
    return model


def test_embed_documents_one_valid_chunk_returns_one_embedding(fake_model):
    chunks = [{"text": "A valid chunk", "metadata": {"source": "test.txt"}}]

    result = embedder.embed_documents(chunks)

    assert len(result) == 1
    assert result[0] == {
        "text": "A valid chunk",
        "metadata": {"source": "test.txt"},
        "embedding": [0.1, 0.2, 0.3],
    }
    assert fake_model.encoded_texts == ["A valid chunk"]


def test_embed_documents_multiple_chunks_returns_same_number_of_embeddings(fake_model):
    chunks = [
        {"text": "First chunk", "metadata": {"chunk_index": 0}},
        {"text": "Second chunk", "metadata": {"chunk_index": 1}},
    ]

    result = embedder.embed_documents(chunks)

    assert len(result) == len(chunks)
    assert [item["text"] for item in result] == ["First chunk", "Second chunk"]
    assert all(item["embedding"] for item in result)


def test_embed_documents_empty_list_raises_value_error():
    with pytest.raises(ValueError, match="Chunks list cannot be empty"):
        embedder.embed_documents([])


@pytest.mark.parametrize("chunks", ["not a list", {"text": "a chunk"}, ("chunk",)])
def test_embed_documents_invalid_container_type_raises_type_error(chunks):
    with pytest.raises(TypeError, match="list of chunk dictionaries"):
        embedder.embed_documents(chunks)


def test_embed_documents_invalid_chunk_type_raises_type_error():
    with pytest.raises(TypeError, match="Chunk at index 0 must be a dictionary"):
        embedder.embed_documents(["not a chunk dictionary"])


@pytest.mark.parametrize("chunk", [{}, {"text": None}, {"text": 123}])
def test_embed_documents_missing_or_non_string_text_raises_type_error(chunk):
    with pytest.raises(TypeError, match="must contain string text"):
        embedder.embed_documents([chunk])


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_embed_documents_empty_or_whitespace_text_raises_value_error(text):
    with pytest.raises(ValueError, match="cannot contain empty text"):
        embedder.embed_documents([{"text": text}])
