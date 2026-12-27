from datetime import datetime, timezone

from sqlalchemy.schema import ColumnDefault

from agentic_memory.models import Episode
from agentic_memory.persistence import MongoRepository


def test_mongo_document_evaluates_context_aware_column_defaults(monkeypatch) -> None:
    expected = datetime(2026, 1, 1, tzinfo=timezone.utc)
    created_at = Episode.__table__.c.created_at
    monkeypatch.setattr(created_at, "default", ColumnDefault(lambda ctx: expected))
    episode = Episode(
        id="episode-1",
        tenant_id="tenant-1",
        source="conversation",
        content="A test event.",
        occurred_at=expected,
    )

    document = MongoRepository._document(episode)

    assert document["created_at"] == expected
    assert episode.created_at == expected


def test_mongo_document_evaluates_zero_argument_column_defaults() -> None:
    episode = Episode(
        id="episode-2",
        tenant_id="tenant-1",
        source="conversation",
        content="A test event.",
        occurred_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    document = MongoRepository._document(episode)

    assert isinstance(document["created_at"], datetime)
    assert document["attributes"] == {}
