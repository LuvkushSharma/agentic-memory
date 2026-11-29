"""Database engine and request-scoped SQLAlchemy sessions."""

import os
from collections.abc import Generator
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

load_dotenv(override=False)

DEFAULT_DATABASE_URL = "sqlite:///./.local/agentic_memory.db"


def get_database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def _create_engine(database_url: str) -> Engine:
    connect_args: dict[str, object] = {}
    if database_url.startswith("sqlite:"):
        connect_args["check_same_thread"] = False
        if database_url != "sqlite:///:memory:":
            sqlite_path = database_url.removeprefix("sqlite:///")
            Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)

    database_engine = create_engine(database_url, connect_args=connect_args)

    if database_url.startswith("sqlite:"):

        @event.listens_for(database_engine, "connect")
        def _enable_sqlite_foreign_keys(connection, _record) -> None:  # type: ignore[no-untyped-def]
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return database_engine


engine = _create_engine(get_database_url())
SessionFactory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db_session() -> Generator[Session, None, None]:
    """Yield one session per request and always close it afterward."""
    with SessionFactory() as session:
        yield session
