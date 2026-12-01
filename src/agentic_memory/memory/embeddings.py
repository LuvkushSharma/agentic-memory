"""Provider-neutral embedding generation with Gemini as the first adapter."""

import math
from functools import lru_cache
from typing import Protocol

from fastapi import HTTPException, status
from agentic_memory.config import EmbeddingSettings, get_embedding_settings
from agentic_memory.observability import observation


class EmbeddingProvider(Protocol):
    model: str
    dimensions: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def close(self) -> None: ...


def _normalize(values: list[float], dimensions: int) -> list[float]:
    if len(values) != dimensions:
        raise ValueError("Embedding provider returned an unexpected vector dimension")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Embedding provider returned a non-finite vector value")
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        raise ValueError("Embedding provider returned a zero vector")
    return [value / norm for value in values]


class GoogleEmbeddingProvider:
    """Gemini retrieval embeddings. Text content is sent only to the provider."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        from google import genai
        from google.genai import types

        self._client = genai.Client(
            api_key=settings.api_key,
            http_options=types.HttpOptions(timeout=30_000),
        )
        self._types = types
        self.model = settings.model
        self.dimensions = settings.dimensions

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        # Gemini Embedding 001 supports batched strings. Bound batch sizes so
        # extraction episodes with many candidates cannot create huge requests.
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 100):
            batch = texts[start : start + 100]
            with observation(
                "memory.embedding.model_call",
                as_type="generation",
                model=self.model,
                input_metadata={"text_count": len(batch), "task_type": task_type},
                metadata={"provider": "google", "dimensions": self.dimensions},
            ) as generation:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=self._types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dimensions,
                    ),
                )
                embeddings = getattr(response, "embeddings", None) or []
                if len(embeddings) != len(batch):
                    raise ValueError("Embedding provider returned an unexpected result count")
                batch_vectors = [
                    _normalize(list(embedding.values or []), self.dimensions)
                    for embedding in embeddings
                ]
                vectors.extend(batch_vectors)
                if generation is not None:
                    generation.update(output={"vector_count": len(batch_vectors)})
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def close(self) -> None:
        self._client.close()


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    return GoogleEmbeddingProvider(get_embedding_settings())


def embedding_provider_dependency() -> EmbeddingProvider:
    try:
        return get_embedding_provider()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Semantic search is not configured",
        ) from exc


def close_embedding_provider() -> None:
    if get_embedding_provider.cache_info().currsize:
        get_embedding_provider().close()
        get_embedding_provider.cache_clear()
