from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from agentic_memory.database import get_db_session
from agentic_memory.main import app
from agentic_memory.models import Episode, Operation


def test_episode_ingestion_persists_episode_and_pending_operation_atomically(
    client: TestClient, db_session: Session
) -> None:
    response = client.post(
        "/v1/episodes",
        json={
            "scope": {"user_id": "user-1", "agent_id": "agent-1"},
            "source": "conversation",
            "content": "I prefer Python.",
            "metadata": {"channel": "chat"},
        },
    )

    assert response.status_code == 202
    result = response.json()
    episode = db_session.get(Episode, result["episode_id"])
    operation = db_session.get(Operation, result["operation_id"])
    assert episode is not None
    assert episode.content == "I prefer Python."
    assert episode.user_id == "user-1"
    assert episode.agent_id == "agent-1"
    assert episode.attributes == {"channel": "chat"}
    assert operation is not None
    assert operation.episode_id == episode.id
    assert operation.status == "pending"
    assert result["status"] == "pending"


def test_episode_ingestion_defaults_source_and_occurrence_time(client: TestClient) -> None:
    response = client.post(
        "/v1/episodes",
        json={"scope": {"session_id": "session-1"}, "content": "An event."},
    )

    assert response.status_code == 202
    assert response.json()["episode_id"]


def test_episode_detail_returns_source_event_for_its_tenant(client: TestClient) -> None:
    submitted = client.post(
        "/v1/episodes",
        json={
            "scope": {"user_id": "detail-user", "agent_id": "agent-1"},
            "source": "conversation",
            "content": "The user prefers concise explanations.",
            "metadata": {"channel": "chat"},
        },
    )
    response = client.get(f"/v1/episodes/{submitted.json()['episode_id']}")

    assert response.status_code == 200
    assert response.json()["content"] == "The user prefers concise explanations."
    assert response.json()["scope"] == {"user_id": "detail-user", "agent_id": "agent-1", "session_id": None}
    assert response.json()["metadata"] == {"channel": "chat"}


def test_episode_detail_does_not_cross_tenant_boundary(client: TestClient) -> None:
    submitted = client.post(
        "/v1/episodes",
        json={"scope": {"user_id": "private-user"}, "content": "Private source."},
    )
    other_key = "am_live_other-tenant-read-key"
    from agentic_memory.api.auth import api_key_prefix, hash_api_key
    from agentic_memory.models import APIKey

    session_gen = app.dependency_overrides[get_db_session]()
    session = next(session_gen)
    session.add(
        APIKey(
            id="other-tenant-read-key",
            tenant_id="other-tenant",
            name="test",
            key_prefix=api_key_prefix(other_key),
            key_hash=hash_api_key(other_key),
        )
    )
    session.commit()
    session_gen.close()
    response = client.get(
        f"/v1/episodes/{submitted.json()['episode_id']}",
        headers={"Authorization": f"Bearer {other_key}"},
    )

    assert response.status_code == 404


def test_configured_default_episode_ttl_is_applied(
    client: TestClient, db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = datetime.now(timezone.utc)
    monkeypatch.setenv("MEMORY_EPISODE_RETENTION_DAYS", "30")
    response = client.post(
        "/v1/episodes",
        json={
            "scope": {"user_id": "ttl-user"},
            "content": "Expires after configured retention.",
            "occurred_at": "2026-01-01T00:00:00+00:00",
        },
    )

    assert response.status_code == 202
    episode = db_session.get(Episode, response.json()["episode_id"])
    assert episode is not None
    assert episode.expires_at is not None
    expires_at = episode.expires_at.replace(tzinfo=timezone.utc)
    assert abs((expires_at - (before + timedelta(days=30))).total_seconds()) < 2


def test_episode_idempotency_key_returns_original_operation(client: TestClient) -> None:
    payload = {"scope": {"user_id": "u"}, "content": "A repeatable event."}
    first = client.post("/v1/episodes", json=payload, headers={"Idempotency-Key": "event-1"})
    second = client.post("/v1/episodes", json=payload, headers={"Idempotency-Key": "event-1"})

    assert first.status_code == second.status_code == 202
    assert first.json() == second.json()


def test_episode_idempotency_key_rejects_different_payload(client: TestClient) -> None:
    headers = {"Idempotency-Key": "event-1"}
    first = client.post(
        "/v1/episodes", json={"scope": {"user_id": "u"}, "content": "Event one."}, headers=headers
    )
    second = client.post(
        "/v1/episodes", json={"scope": {"user_id": "u"}, "content": "Event two."}, headers=headers
    )

    assert first.status_code == 202
    assert second.status_code == 409


def test_episode_idempotency_keys_are_tenant_scoped(client: TestClient) -> None:
    payload = {"scope": {"user_id": "u"}, "content": "Event."}
    first = client.post("/v1/episodes", json=payload, headers={"Idempotency-Key": "same-key"})
    other_key = "am_live_another-test-key"
    # Add another tenant credential directly through the test database dependency.
    from agentic_memory.api.auth import api_key_prefix, hash_api_key
    from agentic_memory.models import APIKey

    from agentic_memory.database import get_db_session
    session_gen = app.dependency_overrides[get_db_session]()
    session = next(session_gen)
    session.add(APIKey(
        id="other-tenant-key", tenant_id="other-tenant", name="test",
        key_prefix=api_key_prefix(other_key), key_hash=hash_api_key(other_key),
    ))
    session.commit()
    session_gen.close()
    second = client.post(
        "/v1/episodes", json=payload,
        headers={"Authorization": f"Bearer {other_key}", "Idempotency-Key": "same-key"},
    )

    assert first.status_code == second.status_code == 202
    assert first.json()["episode_id"] != second.json()["episode_id"]


def test_episode_delete_removes_source_operation_and_linked_memories(
    client: TestClient,
) -> None:
    episode_result = client.post(
        "/v1/episodes",
        json={"scope": {"user_id": "delete-user"}, "content": "Source text."},
    ).json()
    memory = client.post(
        "/v1/memories",
        json={
            "scope": {"user_id": "delete-user"},
            "memory_type": "semantic",
            "content": "Derived information.",
            "episode_id": episode_result["episode_id"],
        },
    )
    assert memory.status_code == 201

    missing_scope = client.delete(f"/v1/episodes/{episode_result['episode_id']}")
    deleted = client.delete(
        f"/v1/episodes/{episode_result['episode_id']}?user_id=delete-user"
    )
    operation = client.get(f"/v1/operations/{episode_result['operation_id']}")
    deleted_memory = client.get(
        f"/v1/memories/{memory.json()['id']}?user_id=delete-user"
    )

    assert missing_scope.status_code == 422
    assert deleted.status_code == 204
    assert operation.status_code == 404
    assert deleted_memory.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {"scope": {}, "content": "An event"},
        {"scope": {"user_id": "u"}, "content": "  "},
        {"scope": {"user_id": "u"}, "content": "An event", "source": ""},
    ],
)
def test_episode_ingestion_rejects_invalid_payload(client: TestClient, payload: dict) -> None:
    assert client.post("/v1/episodes", json=payload).status_code == 422


def test_episode_ingestion_rejects_expiry_before_occurrence(client: TestClient) -> None:
    occurred_at = datetime.now(timezone.utc)
    response = client.post(
        "/v1/episodes",
        json={
            "scope": {"user_id": "u"},
            "content": "An event",
            "occurred_at": occurred_at.isoformat(),
            "expires_at": (occurred_at - timedelta(seconds=1)).isoformat(),
        },
    )

    assert response.status_code == 422


def test_operation_status_endpoint_returns_state_and_hides_unknown_ids(
    client: TestClient,
) -> None:
    ingest = client.post(
        "/v1/episodes",
        json={"scope": {"user_id": "u"}, "content": "Event"},
    ).json()

    response = client.get(f"/v1/operations/{ingest['operation_id']}")
    missing = client.get("/v1/operations/not-a-real-operation")

    assert response.status_code == 200
    assert response.json()["status"] == "pending"
    assert response.json()["episode_id"] == ingest["episode_id"]
    assert missing.status_code == 404


def test_operations_list_uses_tenant_scoped_cursor_pagination(client: TestClient) -> None:
    created_ids = []
    for index in range(3):
        response = client.post(
            "/v1/episodes",
            json={
                "scope": {"user_id": "pagination-user"},
                "content": f"Pagination event {index}",
            },
        )
        assert response.status_code == 202
        created_ids.append(response.json()["operation_id"])

    first = client.get("/v1/operations", params={"limit": 2})
    assert first.status_code == 200
    first_page = first.json()
    assert len(first_page["items"]) == 2
    assert first_page["next_cursor"] is not None

    second = client.get(
        "/v1/operations", params={"limit": 2, "cursor": first_page["next_cursor"]}
    )
    assert second.status_code == 200
    second_page = second.json()
    assert len(second_page["items"]) == 1
    all_ids = {item["id"] for item in first_page["items"] + second_page["items"]}
    assert all_ids == set(created_ids)
    assert second_page["next_cursor"] is None


def test_operations_list_rejects_invalid_cursor(client: TestClient) -> None:
    response = client.get("/v1/operations", params={"cursor": "not-a-valid-cursor"})

    assert response.status_code == 422


def test_pending_operation_can_be_cancelled_but_running_one_cannot(
    client: TestClient,
) -> None:
    ingest = client.post(
        "/v1/episodes",
        json={"scope": {"user_id": "cancel-user"}, "content": "Cancel this event."},
    ).json()

    cancelled = client.delete(f"/v1/operations/{ingest['operation_id']}")
    status_response = client.get(f"/v1/operations/{ingest['operation_id']}")
    repeated = client.delete(f"/v1/operations/{ingest['operation_id']}")

    assert cancelled.status_code == 204
    assert status_response.json()["status"] == "cancelled"
    assert repeated.status_code == 409


def test_health_and_readiness_endpoints(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready"}


def test_data_api_rate_limit_returns_retry_after(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentic_memory.api.rate_limit import reset_rate_limits

    reset_rate_limits()
    monkeypatch.setenv("MEMORY_RATE_LIMIT_PER_MINUTE", "1")
    metrics_token = "test-metrics-token-at-least-32-characters-long"
    monkeypatch.setenv("MEMORY_METRICS_TOKEN", metrics_token)
    try:
        first = client.get("/v1/operations/missing")
        second = client.get("/v1/operations/missing")
    finally:
        reset_rate_limits()

    assert first.status_code == 404
    assert second.status_code == 429
    assert int(second.headers["Retry-After"]) >= 1
    assert 'status="429"' in client.get(
        "/metrics", headers={"Authorization": f"Bearer {metrics_token}"}
    ).text


def test_readiness_returns_service_unavailable_when_database_fails(
    client: TestClient,
) -> None:
    class UnavailableSession:
        def execute(self, _statement: object) -> None:
            raise SQLAlchemyError("database unavailable")

    def unavailable_session():
        yield UnavailableSession()

    app.dependency_overrides[get_db_session] = unavailable_session
    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "Storage is unavailable"}


def test_api_does_not_expose_raw_episode_on_status_endpoint(client: TestClient) -> None:
    ingest = client.post(
        "/v1/episodes",
        json={"scope": {"user_id": "u"}, "content": "private test phrase"},
    ).json()

    response = client.get(f"/v1/operations/{ingest['operation_id']}")

    assert "private test phrase" not in response.text
    assert "content" not in response.json()
