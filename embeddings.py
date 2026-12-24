import math
import os

import httpx
import ollama


class EmbeddingError(RuntimeError):
    pass


class OllamaEmbeddings:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        client: object | None = None,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        self.base_url = base_url or os.getenv(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )
        self.client = client if client is not None else ollama.Client(host=self.base_url)

    def embed_text(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Embedding input must be a non-empty string")
        try:
            response = self.client.embeddings(model=self.model, prompt=text)
            try:
                embedding = [float(value) for value in response.embedding]
            except (AttributeError, TypeError, ValueError) as exc:
                raise EmbeddingError("Ollama returned an invalid embedding vector") from exc
            if not embedding or not all(math.isfinite(value) for value in embedding):
                raise EmbeddingError("Ollama returned an empty or non-finite embedding")
            return embedding
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise EmbeddingError(
                    f"Embedding model '{self.model}' is unavailable. "
                    f"Download it with: ollama pull {self.model}"
                ) from exc
            raise EmbeddingError(
                f"Ollama embedding request failed (HTTP {exc.status_code}): {exc.error}"
            ) from exc
        except httpx.ConnectError as exc:
            raise EmbeddingError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Make sure Ollama is installed and running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise EmbeddingError(
                f"Ollama at {self.base_url} timed out while creating embeddings."
            ) from exc
