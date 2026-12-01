import pytest

from agentic_memory.config import EmbeddingSettings, get_embedding_settings
from agentic_memory.memory.embeddings import GoogleEmbeddingProvider, _normalize


def test_normalize_checks_expected_dimension_and_unit_norm() -> None:
    vector = _normalize([3.0, 4.0], 2)

    assert vector == pytest.approx([0.6, 0.8])


@pytest.mark.parametrize("values", [[], [float("nan"), 1.0], [float("inf"), 1.0]])
def test_normalize_rejects_invalid_vectors(values: list[float]) -> None:
    with pytest.raises(ValueError):
        _normalize(values, 2)


def test_embedding_settings_reject_schema_dimension_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("MEMORY_EMBEDDING_DIMENSIONS", "1536")

    with pytest.raises(ValueError, match="fixed at 768"):
        get_embedding_settings()


def test_google_adapter_uses_retrieval_task_types_and_normalizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google import genai

    class FakeModels:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def embed_content(self, **kwargs: object) -> object:
            self.calls.append(kwargs)

            class Embedding:
                values = [3.0] + [0.0] * 767

            class Response:
                embeddings = [Embedding() for _ in kwargs["contents"]]

            return Response()

    class FakeClient:
        def __init__(self) -> None:
            self.models = FakeModels()

        def close(self) -> None:
            pass

    client = FakeClient()
    monkeypatch.setattr(genai, "Client", lambda **_kwargs: client)
    provider = GoogleEmbeddingProvider(
        EmbeddingSettings(
            provider="google",
            model="test-embedding-model",
            api_key="synthetic-test-key",
            dimensions=768,
        )
    )

    documents = provider.embed_documents(["first", "second"])
    query = provider.embed_query("search term")

    assert len(documents) == 2
    assert len(documents[0]) == 768
    assert documents[0][0] == 1.0
    assert query[0] == 1.0
    assert client.models.calls[0]["contents"] == ["first", "second"]
    assert client.models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert client.models.calls[1]["config"].task_type == "RETRIEVAL_QUERY"
