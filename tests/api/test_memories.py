from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from agentic_memory.models import Episode, Memory, MemoryEmbedding


def create_memory(
    client: TestClient,
    *,
    user_id: str = "user-1",
    memory_type: str = "semantic",
    content: str = "The user prefers Python for backend services.",
    **extra: object,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "scope": {"user_id": user_id},
        "memory_type": memory_type,
        "content": content,
    }
    payload.update(extra)
    response = client.post("/v1/memories", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.parametrize("memory_type", ["episodic", "semantic", "procedural"])
def test_create_memory_accepts_each_supported_type(
    client: TestClient, memory_type: str
) -> None:
    result = create_memory(client, memory_type=memory_type)

    assert result["memory_type"] == memory_type
    assert result["scope"] == {"user_id": "user-1", "agent_id": None, "session_id": None}
    assert result["status"] == "active"
    assert result["metadata"] == {}


@pytest.mark.parametrize(
    "payload",
    [
        {"scope": {}, "memory_type": "semantic", "content": "hello"},
        {"scope": {"user_id": "u"}, "memory_type": "unknown", "content": "hello"},
        {"scope": {"user_id": "u"}, "memory_type": "semantic", "content": "  "},
        {
            "scope": {"user_id": "u"},
            "memory_type": "semantic",
            "content": "hello",
            "confidence": 1.1,
        },
        {
            "scope": {"user_id": "u"},
            "memory_type": "semantic",
            "content": "hello",
            "valid_from": "2026-01-02T00:00:00Z",
            "valid_until": "2026-01-01T00:00:00Z",
        },
    ],
)
def test_create_memory_rejects_invalid_request(client: TestClient, payload: dict) -> None:
    assert client.post("/v1/memories", json=payload).status_code == 422


def test_create_memory_trims_content_and_scope(client: TestClient) -> None:
    result = create_memory(
        client,
        user_id="  user-1  ",
        content="  Keep this fact.  ",
    )

    assert result["scope"]["user_id"] == "user-1"
    assert result["content"] == "Keep this fact."


@pytest.mark.parametrize(
    "scope",
    [
        {"user_id": "user-1"},
        {"agent_id": "agent-1"},
        {"session_id": "session-1"},
        {"user_id": "user-1", "agent_id": "agent-1", "session_id": "session-1"},
    ],
)
def test_create_and_get_support_each_scope_dimension(
    client: TestClient, scope: dict[str, str]
) -> None:
    created = client.post(
        "/v1/memories",
        json={"scope": scope, "memory_type": "semantic", "content": "A fact"},
    )

    assert created.status_code == 201
    query = "&".join(f"{key}={value}" for key, value in scope.items())
    fetched = client.get(f"/v1/memories/{created.json()['id']}?{query}")
    assert fetched.status_code == 200


def test_create_memory_links_only_an_existing_episode_with_matching_scope(
    client: TestClient, db_session: Session, tenant_id: str
) -> None:
    episode = Episode(
        id="episode-1",
        tenant_id=tenant_id,
        user_id="user-1",
        agent_id=None,
        session_id=None,
        source="conversation",
        content="source content",
        occurred_at=datetime.now(timezone.utc),
        attributes={},
    )
    db_session.add(episode)
    db_session.commit()

    missing = client.post(
        "/v1/memories",
        json={
            "scope": {"user_id": "user-1"},
            "memory_type": "semantic",
            "content": "Fact",
            "episode_id": "missing",
        },
    )
    mismatch = client.post(
        "/v1/memories",
        json={
            "scope": {"user_id": "someone-else"},
            "memory_type": "semantic",
            "content": "Fact",
            "episode_id": "episode-1",
        },
    )
    linked = client.post(
        "/v1/memories",
        json={
            "scope": {"user_id": "user-1"},
            "memory_type": "semantic",
            "content": "Fact",
            "episode_id": "episode-1",
        },
    )

    assert missing.status_code == 404
    assert mismatch.status_code == 422
    assert linked.status_code == 201
    assert linked.json()["episode_id"] == "episode-1"


def test_create_memory_cannot_broaden_source_episode_scope(
    client: TestClient, db_session: Session, tenant_id: str
) -> None:
    db_session.add(
        Episode(
            id="scoped-episode",
            tenant_id=tenant_id,
            user_id="user-1",
            agent_id="agent-1",
            session_id="session-1",
            source="conversation",
            content="source content",
            occurred_at=datetime.now(timezone.utc),
            attributes={},
        )
    )
    db_session.commit()

    response = client.post(
        "/v1/memories",
        json={
            "scope": {"user_id": "user-1"},
            "memory_type": "semantic",
            "content": "A fact",
            "episode_id": "scoped-episode",
        },
    )

    assert response.status_code == 422


def test_get_memory_requires_matching_scope(client: TestClient) -> None:
    memory = create_memory(client)
    memory_id = memory["id"]

    assert client.get(f"/v1/memories/{memory_id}").status_code == 422
    assert client.get(f"/v1/memories/{memory_id}?user_id=other").status_code == 404
    response = client.get(f"/v1/memories/{memory_id}?user_id=user-1")
    assert response.status_code == 200
    assert response.json()["id"] == memory_id


def test_delete_memory_is_scoped_and_returns_no_content(client: TestClient) -> None:
    memory = create_memory(client)
    memory_id = memory["id"]

    assert client.delete(f"/v1/memories/{memory_id}").status_code == 422
    assert client.delete(f"/v1/memories/{memory_id}?user_id=other").status_code == 404
    assert client.delete(f"/v1/memories/{memory_id}?user_id=user-1").status_code == 204
    assert client.get(f"/v1/memories/{memory_id}?user_id=user-1").status_code == 404


def test_search_ranks_by_matching_terms_and_isolates_scope(client: TestClient) -> None:
    create_memory(client, content="Python backend development")
    create_memory(client, content="Python language preference")
    create_memory(client, user_id="user-2", content="Python backend deployment")

    response = client.post(
        "/v1/memories/search",
        json={"scope": {"user_id": "user-1"}, "query": "Python backend", "mode": "lexical"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["retrieval_method"] == "lexical"
    assert len(body["results"]) == 2
    assert body["results"][0]["score"] == 2
    assert body["results"][1]["score"] == 1
    assert all(row["scope"]["user_id"] == "user-1" for row in body["results"])


def test_search_applies_type_lifecycle_and_validity_filters(
    client: TestClient, db_session: Session, tenant_id: str
) -> None:
    now = datetime.now(timezone.utc)
    create_memory(client, memory_type="semantic", content="Python preference")
    db_session.add_all(
        [
            Memory(
                id="future",
                tenant_id=tenant_id,
                user_id="user-1",
                memory_type="semantic",
                content="Python future fact",
                valid_from=now + timedelta(days=1),
                attributes={},
            ),
            Memory(
                id="expired",
                tenant_id=tenant_id,
                user_id="user-1",
                memory_type="semantic",
                content="Python expired fact",
                valid_until=now - timedelta(days=1),
                attributes={},
            ),
            Memory(
                id="superseded",
                tenant_id=tenant_id,
                user_id="user-1",
                memory_type="semantic",
                content="Python old fact",
                status="superseded",
                attributes={},
            ),
            Memory(
                id="procedural",
                tenant_id=tenant_id,
                user_id="user-1",
                memory_type="procedural",
                content="Python build steps",
                attributes={},
            ),
        ]
    )
    db_session.commit()

    response = client.post(
        "/v1/memories/search",
        json={
            "scope": {"user_id": "user-1"},
            "query": "Python",
            "memory_types": ["semantic"],
            "mode": "lexical",
        },
    )

    assert response.status_code == 200
    assert [row["content"] for row in response.json()["results"]] == [
        "Python preference"
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"scope": {"user_id": "u"}, "query": ""},
        {"scope": {}, "query": "Python"},
        {"scope": {"user_id": "u"}, "query": "Python", "limit": 0},
        {
            "scope": {"user_id": "u"},
            "query": "Python",
            "memory_types": ["unknown"],
        },
    ],
)
def test_search_rejects_invalid_request(client: TestClient, payload: dict) -> None:
    assert client.post("/v1/memories/search", json=payload).status_code == 422


def test_search_returns_empty_for_punctuation_only_query(client: TestClient) -> None:
    create_memory(client)
    response = client.post(
        "/v1/memories/search",
        json={"scope": {"user_id": "user-1"}, "query": "!!! ???", "mode": "lexical"},
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_search_treats_underscore_as_a_literal_character(client: TestClient) -> None:
    create_memory(client, content="abXcd")

    response = client.post(
        "/v1/memories/search",
        json={"scope": {"user_id": "user-1"}, "query": "ab_cd", "mode": "lexical"},
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_semantic_search_finds_synonymous_wording(client: TestClient) -> None:
    preferred = create_memory(client, content="The user prefers concise responses.")
    create_memory(client, content="The user likes dark mode on mobile.")

    response = client.post(
        "/v1/memories/search",
        json={
            "scope": {"user_id": "user-1"},
            "query": "Does this person like brief answers?",
            "mode": "semantic",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["retrieval_method"] == "semantic"
    assert body["results"][0]["id"] == preferred["id"]


def test_hybrid_search_combines_lexical_and_semantic_results(client: TestClient) -> None:
    lexical_match = create_memory(client, content="Use Python for the backend.")
    semantic_match = create_memory(client, content="The user likes concise responses.")

    response = client.post(
        "/v1/memories/search",
        json={
            "scope": {"user_id": "user-1"},
            "query": "Python for short answers",
            "mode": "hybrid",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["retrieval_method"] == "hybrid"
    assert {row["id"] for row in body["results"]} == {
        lexical_match["id"],
        semantic_match["id"],
    }


def test_semantic_search_isolated_by_authenticated_tenant(
    client: TestClient, db_session: Session
) -> None:
    own = create_memory(client, content="The user prefers concise responses.")
    foreign = Memory(
        id="other-tenant-semantic-memory",
        tenant_id="different-tenant",
        user_id="user-1",
        memory_type="semantic",
        content="The user prefers concise responses.",
        attributes={},
    )
    db_session.add(foreign)
    db_session.flush()
    db_session.add(
        MemoryEmbedding(
            memory_id=foreign.id,
            tenant_id=foreign.tenant_id,
            model="test-embedding-model",
            dimensions=768,
            embedding=[1.0] + [0.0] * 767,
        )
    )
    db_session.commit()

    response = client.post(
        "/v1/memories/search",
        json={
            "scope": {"user_id": "user-1"},
            "query": "How does the user like their answers?",
            "mode": "semantic",
        },
    )

    assert response.status_code == 200
    assert [row["id"] for row in response.json()["results"]] == [own["id"]]


def test_direct_memory_write_returns_safe_error_if_embedding_service_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, db_session: Session
) -> None:
    from agentic_memory.api.routes import memories as memory_routes

    def fail_embedding() -> object:
        raise RuntimeError("synthetic provider key must not leak")

    monkeypatch.setattr(memory_routes, "embedding_provider_dependency", fail_embedding)
    response = client.post(
        "/v1/memories",
        json={
            "scope": {"user_id": "user-failure"},
            "memory_type": "semantic",
            "content": "Synthetic memory",
        },
    )

    assert response.status_code == 503
    assert "synthetic provider key" not in response.text
    assert db_session.query(Memory).filter_by(user_id="user-failure").count() == 0


def test_create_memory_normalizes_mixed_timezone_validity_periods(
    client: TestClient,
) -> None:
    response = client.post(
        "/v1/memories",
        json={
            "scope": {"user_id": "user-1"},
            "memory_type": "semantic",
            "content": "A fact",
            "valid_from": "2026-01-01T00:00:00Z",
            "valid_until": "2026-01-02T00:00:00",
        },
    )

    assert response.status_code == 201
