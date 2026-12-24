from collections.abc import Iterator
import hashlib
import re

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from agentic_memory.api.auth import api_key_prefix, hash_api_key
from agentic_memory.api.routes import memories as memory_routes
from agentic_memory.database import get_db_session
from agentic_memory.persistence import SQLAlchemyRepository, get_repository
from agentic_memory.main import app
from agentic_memory.models import APIKey, Base

TEST_API_KEY = "am_live_test-key-for-automated-tests"
TEST_TENANT_ID = "test-tenant"


class FakeEmbeddingProvider:
    model = "test-embedding-model"
    dimensions = 768
    _synonyms = {
        "concise": "brevity",
        "brief": "brevity",
        "short": "brevity",
        "succinct": "brevity",
        "prefers": "preference",
        "prefer": "preference",
        "likes": "preference",
        "like": "preference",
        "responses": "response",
        "response": "response",
        "answers": "response",
        "answer": "response",
    }

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"[a-z]+", text.casefold()):
            token = self._synonyms.get(token, token)
            index = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "big") % self.dimensions
            vector[index] += 1.0
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def close(self) -> None:
        pass


@pytest.fixture
def database() -> Iterator[sessionmaker[Session]]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _record) -> None:  # type: ignore[no-untyped-def]
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    try:
        yield factory
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture
def db_session(database: sessionmaker[Session]) -> Iterator[Session]:
    with database() as session:
        yield session


@pytest.fixture
def client(
    database: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    embedding_provider = FakeEmbeddingProvider()
    monkeypatch.setattr(
        memory_routes,
        "embedding_provider_dependency",
        lambda: embedding_provider,
    )
    def override_get_db_session() -> Iterator[Session]:
        with database() as session:
            yield session

    def override_get_repository() -> SQLAlchemyRepository:
        return SQLAlchemyRepository(database)

    app.dependency_overrides[get_db_session] = override_get_db_session
    app.dependency_overrides[get_repository] = override_get_repository
    try:
        with database() as session:
            session.add(
                APIKey(
                    id="test-api-key-id",
                    tenant_id=TEST_TENANT_ID,
                    name="pytest",
                    key_prefix=api_key_prefix(TEST_API_KEY),
                    key_hash=hash_api_key(TEST_API_KEY),
                )
            )
            session.commit()
        with TestClient(
            app, headers={"Authorization": f"Bearer {TEST_API_KEY}"}
        ) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def tenant_id() -> str:
    return TEST_TENANT_ID
