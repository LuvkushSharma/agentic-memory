from datetime import datetime, timezone

import pytest
from sqlalchemy.orm import Session, sessionmaker

from agentic_memory import admin
from agentic_memory.models import Memory, MemoryEmbedding


class FakeEmbeddingProvider:
    model = "test-model-v2"
    dimensions = 768

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 1.0] + [0.0] * 766 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 1.0] + [0.0] * 766

    def close(self) -> None:
        pass


def test_backfill_adds_vectors_for_existing_memories(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(admin, "SessionFactory", database)
    with database.begin() as session:
        session.add(
            Memory(
                id="existing-memory",
                tenant_id="tenant-existing",
                user_id="user-existing",
                memory_type="semantic",
                content="An older memory without an embedding.",
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                attributes={},
            )
        )

    count = admin.backfill_embeddings(provider=FakeEmbeddingProvider(), batch_size=10)

    with database() as session:
        embedding = session.get(MemoryEmbedding, "existing-memory")
    assert count == 1
    assert embedding is not None
    assert embedding.tenant_id == "tenant-existing"
    assert embedding.model == "test-model-v2"
    assert embedding.embedding[1] == 1.0


def test_backfill_refreshes_vectors_when_model_changes(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(admin, "SessionFactory", database)
    with database.begin() as session:
        session.add(
            Memory(
                id="old-model-memory",
                tenant_id="tenant-existing",
                user_id="user-existing",
                memory_type="semantic",
                content="An older model vector.",
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                attributes={},
            )
        )
        session.add(
            MemoryEmbedding(
                memory_id="old-model-memory",
                tenant_id="tenant-existing",
                model="test-model-v1",
                dimensions=768,
                embedding=[1.0] + [0.0] * 767,
            )
        )

    count = admin.backfill_embeddings(provider=FakeEmbeddingProvider())

    with database() as session:
        embedding = session.get(MemoryEmbedding, "old-model-memory")
    assert count == 1
    assert embedding is not None
    assert embedding.model == "test-model-v2"
    assert embedding.embedding[0] == 0.0
    assert embedding.embedding[1] == 1.0
