from types import SimpleNamespace

import httpx
import ollama
import pytest

from embeddings import EmbeddingError, OllamaEmbeddings


class FakeEmbeddingClient:
    def __init__(self, embedding=None, error=None):
        self.embedding = embedding
        self.error = error
        self.calls = []

    def embeddings(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(embedding=self.embedding)


def test_ollama_embeddings_calls_configured_model():
    client = FakeEmbeddingClient([0.1, 0.2, 0.3])
    embedding = OllamaEmbeddings(model="test-embed", client=client)

    vector = embedding.embed_text("Inspect belt tension")

    assert vector == [0.1, 0.2, 0.3]
    assert client.calls == [
        {"model": "test-embed", "prompt": "Inspect belt tension"}
    ]


def test_ollama_embeddings_rejects_empty_input():
    embedding = OllamaEmbeddings(client=FakeEmbeddingClient([0.1]))

    with pytest.raises(ValueError, match="non-empty"):
        embedding.embed_text(" ")


def test_ollama_embeddings_rejects_invalid_vector():
    embedding = OllamaEmbeddings(
        client=FakeEmbeddingClient(["not-a-number"])
    )

    with pytest.raises(EmbeddingError, match="invalid embedding vector"):
        embedding.embed_text("inspection")


def test_ollama_embeddings_reports_missing_model():
    client = FakeEmbeddingClient(
        error=ollama.ResponseError("model not found", status_code=404)
    )
    embedding = OllamaEmbeddings(model="nomic-embed-text", client=client)

    with pytest.raises(EmbeddingError, match="ollama pull nomic-embed-text"):
        embedding.embed_text("inspection")


def test_ollama_embeddings_reports_connection_failure():
    client = FakeEmbeddingClient(error=httpx.ConnectError("connection refused"))
    embedding = OllamaEmbeddings(client=client)

    with pytest.raises(EmbeddingError, match="Make sure Ollama"):
        embedding.embed_text("inspection")
