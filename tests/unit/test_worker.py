from datetime import datetime, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from agentic_memory import worker
from agentic_memory.memory.extraction import MemoryCandidate
from agentic_memory.models import Episode, Memory, Operation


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

    assert worker.process_one_operation(extractor) is True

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


def test_worker_marks_empty_extraction_succeeded_without_memories(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_id = seed_operation(database)
    monkeypatch.setattr(worker, "SessionFactory", database)

    assert worker.process_one_operation(StubExtractor()) is True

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

    assert worker.process_one_operation(extractor) is True

    with database() as session:
        operation = session.get(Operation, operation_id)
        memories = list(session.scalars(select(Memory)))
    assert operation is not None
    assert operation.status == "failed"
    assert operation.finished_at is not None
    assert "secret-key" not in (operation.error_summary or "")
    assert "secret-key" not in caplog.text
    assert memories == []


def test_worker_returns_false_when_there_is_no_pending_work(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "SessionFactory", database)

    assert worker.process_one_operation(StubExtractor()) is False
