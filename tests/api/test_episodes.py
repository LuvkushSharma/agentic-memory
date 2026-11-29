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


def test_health_and_readiness_endpoints(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready"}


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
