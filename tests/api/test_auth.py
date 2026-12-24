from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from agentic_memory.api.auth import api_key_prefix, hash_api_key
from agentic_memory.models import APIKey, Memory


def test_protected_routes_reject_missing_and_invalid_bearer_keys(
    client: TestClient,
) -> None:
    payload = {
        "scope": {"user_id": "user-1"},
        "memory_type": "semantic",
        "content": "A test fact",
    }

    missing = client.post(
        "/v1/memories", json=payload, headers={"Authorization": ""}
    )
    invalid = client.post(
        "/v1/memories", json=payload, headers={"Authorization": "Bearer invalid"}
    )

    assert missing.status_code == 401
    assert invalid.status_code == 401
    assert invalid.headers["www-authenticate"] == "Bearer"


def test_platform_gateway_can_route_only_with_shared_gateway_key(
    client: TestClient, monkeypatch
) -> None:
    gateway_key = "test-shared-gateway-secret-at-least-32-characters"
    monkeypatch.setenv("MEMORY_GATEWAY_KEY", gateway_key)
    payload = {"scope": {"user_id": "user-1"}, "query": "private"}
    accepted = client.post(
        "/v1/memories/search",
        json=payload,
        headers={"X-Memory-Gateway-Key": gateway_key, "X-Tenant-ID": "signup_tenant-123"},
    )
    rejected = client.post(
        "/v1/memories/search",
        json=payload,
        headers={"Authorization": "", "X-Memory-Gateway-Key": "wrong-secret", "X-Tenant-ID": "signup_tenant-123"},
    )
    malformed = client.post(
        "/v1/memories/search",
        json=payload,
        headers={"X-Memory-Gateway-Key": gateway_key, "X-Tenant-ID": "../demo"},
    )
    assert accepted.status_code == 200
    assert rejected.status_code == 401
    assert malformed.status_code == 400


def test_health_endpoints_remain_public(client: TestClient) -> None:
    assert client.get("/health", headers={"Authorization": ""}).status_code == 200
    assert client.get("/ready", headers={"Authorization": ""}).status_code == 200


def test_api_key_tenant_cannot_read_another_tenants_memory(
    client: TestClient, db_session: Session
) -> None:
    memory_id = str(uuid4())
    db_session.add(
        Memory(
            id=memory_id,
            tenant_id="another-tenant",
            user_id="same-user-id",
            agent_id=None,
            session_id=None,
            episode_id=None,
            superseded_by_id=None,
            memory_type="semantic",
            content="Private tenant fact",
            confidence=0.9,
            valid_from=None,
            valid_until=None,
            status="active",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
            attributes={},
        )
    )
    db_session.commit()

    fetched = client.get(f"/v1/memories/{memory_id}?user_id=same-user-id")
    searched = client.post(
        "/v1/memories/search",
        json={"scope": {"user_id": "same-user-id"}, "query": "Private tenant fact"},
    )

    assert fetched.status_code == 404
    assert searched.status_code == 200
    assert searched.json()["results"] == []


def test_expired_and_revoked_keys_are_rejected(
    client: TestClient, db_session: Session
) -> None:
    now = datetime.now(timezone.utc)
    expired_key = "am_live_expired-key"
    revoked_key = "am_live_revoked-key"
    db_session.add_all(
        [
            APIKey(
                id=str(uuid4()),
                tenant_id="test-tenant",
                name="expired",
                key_prefix=api_key_prefix(expired_key),
                key_hash=hash_api_key(expired_key),
                expires_at=now - timedelta(seconds=1),
            ),
            APIKey(
                id=str(uuid4()),
                tenant_id="test-tenant",
                name="revoked",
                key_prefix=api_key_prefix(revoked_key),
                key_hash=hash_api_key(revoked_key),
                revoked_at=now,
            ),
        ]
    )
    db_session.commit()

    url = "/v1/memories/search"
    payload = {"scope": {"user_id": "user-1"}, "query": "anything"}
    expired = client.post(
        url, json=payload, headers={"Authorization": f"Bearer {expired_key}"}
    )
    revoked = client.post(
        url, json=payload, headers={"Authorization": f"Bearer {revoked_key}"}
    )

    assert expired.status_code == 401
    assert revoked.status_code == 401
