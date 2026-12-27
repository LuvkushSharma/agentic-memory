from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from agentic_memory import worker
from agentic_memory.config import LLMSettings
from agentic_memory.memory import extraction
from agentic_memory.memory.extraction import MemoryCandidate
from agentic_memory.models import Episode, Memory, Operation, TenantLLMProfile


class StubExtractor:
    def __init__(self, candidates: list[MemoryCandidate] | None = None) -> None:
        self.candidates = candidates or []
        self.episodes: list[Episode] = []
        self.error: Exception | None = None

    def extract(self, episode: Episode) -> list[MemoryCandidate]:
        self.episodes.append(episode)
        if self.error is not None:
            raise self.error
        return self.candidates

    def close(self) -> None:
        pass


class StubEmbeddingProvider:
    model = "test-embedding-model"
    dimensions = 768

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 767 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 767

    def close(self) -> None:
        pass


def seed_operation(database: sessionmaker[Session]) -> str:
    episode = Episode(
        id="episode-worker",
        tenant_id="local",
        user_id="user-worker",
        agent_id="agent-worker",
        session_id="session-worker",
        source="conversation",
        content="I prefer Python.",
        occurred_at=datetime.now(timezone.utc),
        attributes={},
    )
    operation = Operation(
        id="operation-worker",
        tenant_id="local",
        episode_id=episode.id,
        status="pending",
    )
    with database.begin() as session:
        session.add_all([episode, operation])
    return operation.id


def test_worker_enforces_selected_memory_types(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    episode = Episode(
        id="episode-selected-types", tenant_id="local", user_id="user-worker",
        agent_id="agent-worker", session_id=None, source="conversation",
        content="Remember the preferred style.", occurred_at=datetime.now(timezone.utc),
        attributes={"memory_types": ["semantic"]},
    )
    operation = Operation(
        id="operation-selected-types", tenant_id="local", episode_id=episode.id,
        status="pending",
    )
    with database.begin() as session:
        session.add_all([episode, operation])
    monkeypatch.setattr(worker, "SessionFactory", database)
    extractor = StubExtractor([
        MemoryCandidate(memory_type="semantic", content="Prefers concise answers", confidence=0.9),
        MemoryCandidate(memory_type="episodic", content="Asked for a summary today", confidence=0.9),
        MemoryCandidate(memory_type="procedural", content="Use a three step response", confidence=0.9),
    ])

    assert worker.process_one_operation(extractor, StubEmbeddingProvider()) is True

    with database() as session:
        memories = list(session.scalars(select(Memory)))
    assert [memory.memory_type for memory in memories] == ["semantic"]


def test_worker_saves_scoped_provenance_linked_memories_atomically(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_id = seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)
    extractor = StubExtractor(
        [
            MemoryCandidate(
                memory_type="semantic", content="Prefers Python", confidence=0.9
            ),
            MemoryCandidate(
                memory_type="semantic", content="prefers python", confidence=0.8
            ),
        ]
    )

    assert worker.process_one_operation(extractor, StubEmbeddingProvider()) is True

    with database() as session:
        operation = session.get(Operation, operation_id)
        memories = list(session.scalars(select(Memory)))
    assert operation is not None
    assert operation.status == "succeeded"
    assert operation.finished_at is not None
    assert operation.error_summary is None
    assert len(memories) == 1
    assert memories[0].episode_id == "episode-worker"
    assert memories[0].user_id == "user-worker"
    assert memories[0].agent_id == "agent-worker"
    assert memories[0].attributes == {"extraction_operation_id": operation_id}
    assert extractor.episodes[0].content == "I prefer Python."
    with database() as session:
        from agentic_memory.models import MemoryEmbedding

        vector = session.get(MemoryEmbedding, memories[0].id)
    assert vector is not None
    assert vector.model == "test-embedding-model"


def test_worker_marks_empty_extraction_succeeded_without_memories(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_id = seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)

    assert worker.process_one_operation(StubExtractor(), StubEmbeddingProvider()) is True

    with database() as session:
        operation = session.get(Operation, operation_id)
        memories = list(session.scalars(select(Memory)))
    assert operation is not None
    assert operation.status == "succeeded"
    assert memories == []


def test_worker_records_safe_failure_and_does_not_store_provider_error(
    database: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    operation_id = seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)
    extractor = StubExtractor()
    extractor.error = RuntimeError("secret-key and raw event details")

    assert worker.process_one_operation(extractor, StubEmbeddingProvider()) is True

    with database() as session:
        operation = session.get(Operation, operation_id)
        memories = list(session.scalars(select(Memory)))
    assert operation is not None
    assert operation.status == "failed"
    assert operation.finished_at is not None
    assert "secret-key" not in (operation.error_summary or "")
    assert "secret-key" not in caplog.text
    assert memories == []


def test_worker_schedules_transient_provider_retry_and_succeeds_next_attempt(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_id = seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)
    monkeypatch.setattr(worker, "_retry_delay_seconds", lambda _attempt: 15)
    extractor = StubExtractor()

    class TemporaryProviderError(RuntimeError):
        code = 503

    extractor.error = TemporaryProviderError("temporary provider failure")
    assert worker.process_one_operation(extractor, StubEmbeddingProvider()) is True

    with database() as session:
        operation = session.get(Operation, operation_id)
        assert operation is not None
        assert operation.status == "pending"
        assert operation.attempt_count == 1
        assert operation.next_attempt_at is not None
        assert operation.lease_expires_at is None
        assert "temporary provider failure" not in (operation.error_summary or "")
        operation.next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.commit()

    extractor.error = None
    assert worker.process_one_operation(extractor, StubEmbeddingProvider()) is True
    with database() as session:
        operation = session.get(Operation, operation_id)
    assert operation is not None
    assert operation.status == "succeeded"
    assert operation.attempt_count == 2


def test_worker_reclaims_operation_after_expired_lease(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_id = seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)
    with database.begin() as session:
        operation = session.get(Operation, operation_id)
        assert operation is not None
        operation.status = "running"
        operation.attempt_count = 1
        operation.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)

    assert worker.process_one_operation(StubExtractor(), StubEmbeddingProvider()) is True
    with database() as session:
        operation = session.get(Operation, operation_id)
    assert operation is not None
    assert operation.status == "succeeded"
    assert operation.attempt_count == 2
    assert operation.lease_expires_at is None


def test_worker_fails_expired_lease_after_attempt_budget(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_id = seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)
    with database.begin() as session:
        operation = session.get(Operation, operation_id)
        assert operation is not None
        operation.status = "running"
        operation.attempt_count = 3
        operation.max_attempts = 3
        operation.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)

    assert worker.process_one_operation(StubExtractor(), StubEmbeddingProvider()) is False

    with database() as session:
        operation = session.get(Operation, operation_id)
    assert operation is not None
    assert operation.status == "failed"
    assert operation.lease_expires_at is None
    assert operation.error_summary == "Worker lease expired after the maximum attempts."


def test_worker_stops_retrying_after_max_attempts(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_id = seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)
    with database.begin() as session:
        operation = session.get(Operation, operation_id)
        assert operation is not None
        operation.attempt_count = 2
        operation.max_attempts = 3
    extractor = StubExtractor()

    class TemporaryProviderError(RuntimeError):
        status_code = 503

    extractor.error = TemporaryProviderError("temporary provider failure")
    assert worker.process_one_operation(extractor, StubEmbeddingProvider()) is True

    with database() as session:
        operation = session.get(Operation, operation_id)
    assert operation is not None
    assert operation.status == "failed"
    assert operation.attempt_count == 3
    assert operation.next_attempt_at is None


def test_worker_returns_false_when_there_is_no_pending_work(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "SessionFactory", database)

    assert worker.process_one_operation(StubExtractor(), StubEmbeddingProvider()) is False


def test_worker_exports_queue_depth_without_tenant_labels(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)

    worker.refresh_queue_metrics()

    from prometheus_client import generate_latest

    metrics = generate_latest().decode()
    assert 'agentic_memory_worker_queue_depth{status="pending"} 1.0' in metrics
    assert 'agentic_memory_worker_queue_depth{status="running"} 0.0' in metrics
    assert "tenant_id" not in metrics


def test_worker_selects_extractor_from_episode_tenant_profile(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_id = seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)
    with database.begin() as session:
        session.add(
            TenantLLMProfile(
                tenant_id="local",
                provider="google",
                model="tenant-model",
                credential_env_name="TENANT_GEMINI_LOCAL",
            )
        )

    expected_settings = LLMSettings(
        provider="google", model="tenant-model", api_key="secret-from-env"
    )
    resolved: list[tuple[str, str]] = []

    def resolve_settings(session: Session, tenant_id: str) -> LLMSettings:
        resolved.append((tenant_id, session.get(TenantLLMProfile, tenant_id).model))
        return expected_settings

    selected = StubExtractor(
        [MemoryCandidate(memory_type="semantic", content="Tenant model used", confidence=1)]
    )
    created_settings: list[LLMSettings] = []

    def create_extractor(settings: LLMSettings) -> StubExtractor:
        created_settings.append(settings)
        return selected

    monkeypatch.setattr(worker, "get_tenant_llm_settings", resolve_settings)
    monkeypatch.setattr(extraction, "create_memory_extractor", create_extractor)

    assert worker.process_one_operation(None, StubEmbeddingProvider()) is True
    assert resolved == [("local", "tenant-model")]
    assert created_settings == [expected_settings]
    assert selected.episodes[0].id == "episode-worker"
    with database() as session:
        operation = session.get(Operation, operation_id)
    assert operation is not None and operation.status == "succeeded"
