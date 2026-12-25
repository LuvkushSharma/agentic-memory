from __future__ import annotations

from typing import Any

from agentic_memory.memory import vector_store


class FakeResponse:
    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.payload = payload or {}

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeClient:
    def __init__(self, responses: list[FakeResponse] | None = None) -> None:
        self.responses = list(responses or [])
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def __enter__(self) -> FakeClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def post(self, path: str, *, json: dict[str, Any]) -> FakeResponse:
        self.requests.append((path, json))
        return self.responses.pop(0) if self.responses else FakeResponse()


def test_pinecone_integrated_identity_does_not_require_gemini_key(monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_VECTOR_STORE", "pinecone")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert vector_store.get_embedding_identity() == (
        "pinecone/llama-text-embed-v2",
        1024,
    )


def test_document_upsert_uses_chunk_text_and_batches_at_96(monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_VECTOR_STORE", "pinecone")
    client = FakeClient()
    monkeypatch.setattr(vector_store, "_client", lambda: client)

    vector_store.upsert_documents(
        tenant_id="tenant-secret",
        records=[
            {"id": f"memory-{index}", "content": "memory text", "metadata": {"status": "active"}}
            for index in range(97)
        ],
    )

    assert [len(payload["documents"]) for _, payload in client.requests] == [96, 1]
    path, payload = client.requests[0]
    assert path == f"/namespaces/{vector_store._namespace('tenant-secret')}/documents/upsert"
    assert payload["documents"][0] == {
        "_id": "memory-0",
        "chunk_text": "memory text",
        "status": "active",
    }
    assert "tenant-secret" not in path


def test_document_search_returns_ids_and_scores(monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_VECTOR_STORE", "pinecone")
    client = FakeClient([FakeResponse({"matches": [{"_id": "memory-1", "_score": 0.91}]})])
    monkeypatch.setattr(vector_store, "_client", lambda: client)

    results = vector_store.query_vectors(
        tenant_id="tenant-secret",
        query="a remembered fact",
        model="pinecone/llama-text-embed-v2",
        scope=type("Scope", (), {"user_id": "user-1", "agent_id": None, "session_id": None})(),
        memory_types=None,
        limit=12,
    )

    path, payload = client.requests[0]
    assert path.endswith("/documents/search")
    assert payload["score_by"] == [
        {"type": "embed", "fields": ["chunk_text"], "query": "a remembered fact"}
    ]
    assert payload["filter"]["user_id"] == {"$eq": "user-1"}
    assert results == [("memory-1", 0.91)]


def test_document_delete_batches_ids_at_1000(monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_VECTOR_STORE", "pinecone")
    client = FakeClient()
    monkeypatch.setattr(vector_store, "_client", lambda: client)

    vector_store.delete_vectors(
        tenant_id="tenant-secret", memory_ids=[f"memory-{index}" for index in range(1001)]
    )

    assert [len(payload["ids"]) for _, payload in client.requests] == [1000, 1]
    assert all(path.endswith("/documents/delete") for path, _ in client.requests)
