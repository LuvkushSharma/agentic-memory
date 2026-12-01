from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from agentic_memory.api.auth import api_key_prefix, hash_api_key
from agentic_memory.database import get_db_session
from agentic_memory.main import app
from agentic_memory.models import APIKey, Base

TEST_API_KEY = "am_live_test-key-for-automated-tests"
TEST_TENANT_ID = "test-tenant"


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
def client(database: sessionmaker[Session]) -> Iterator[TestClient]:
    def override_get_db_session() -> Iterator[Session]:
        with database() as session:
            yield session

    app.dependency_overrides[get_db_session] = override_get_db_session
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
