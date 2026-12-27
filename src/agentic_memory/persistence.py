"""Database-independent persistence ports and SQL/Mongo adapters.

Domain and API code supplies entity types plus simple field filters. The
adapters own query syntax, connection handling, and atomic queue claims.
"""

from __future__ import annotations

from typing import Any, Protocol, TypeVar
from functools import lru_cache

from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.exc import IntegrityError

from agentic_memory.models import APIKey, Episode, Memory, MemoryEmbedding, Operation, TenantLLMProfile

Entity = TypeVar("Entity")
_ENTITY_TYPES = (APIKey, Episode, Memory, MemoryEmbedding, Operation, TenantLLMProfile)


def _evaluate_column_default(default: Any) -> Any:
    """Evaluate a SQLAlchemy column default outside a SQLAlchemy session.

    SQLAlchemy wraps callable defaults in a function that accepts an execution
    context, even when the original callable takes no arguments. The Mongo
    adapter has no SQLAlchemy context; defaults used here do not need one.
    """
    if not callable(default):
        return default
    return default(None)


class PersistenceConflict(Exception):
    """A durable uniqueness or state-transition conflict."""


class PersistenceRepository(Protocol):
    def check_connection(self) -> None: ...
    def get(self, entity_type: type[Entity], key: Any) -> Entity | None: ...
    def find_one(self, entity_type: type[Entity], filters: dict[str, Any]) -> Entity | None: ...
    def find_many(self, entity_type: type[Entity], filters: dict[str, Any] | None = None, *, sort: tuple[str, int] | None = None, limit: int | None = None, offset: int = 0) -> list[Entity]: ...
    def insert_many(self, entities: list[object]) -> None: ...
    def update_one(self, entity_type: type[Entity], filters: dict[str, Any], values: dict[str, Any], *, increments: dict[str, int] | None = None) -> bool: ...
    def delete_one(self, entity_type: type[Entity], filters: dict[str, Any]) -> bool: ...
    def delete_many(self, entity_type: type[Entity], filters: dict[str, Any]) -> int: ...
    def count(self, entity_type: type[Entity], filters: dict[str, Any] | None = None) -> int: ...
    def claim_operation(self, now: Any, lease_until: Any) -> str | None: ...
    def complete_operation(self, operation_id: str, memories: list[Memory], embeddings: list[MemoryEmbedding], finished_at: Any) -> bool: ...


def _matches(value: Any, condition: Any) -> bool:
    if not isinstance(condition, dict) or not any(str(key).startswith("$") for key in condition):
        return value == condition
    for operator, expected in condition.items():
        if operator == "$in" and value not in expected: return False
        if operator == "$lt" and not (value is not None and value < expected): return False
        if operator == "$lte" and not (value is not None and value <= expected): return False
        if operator == "$gt" and not (value is not None and value > expected): return False
        if operator == "$gte" and not (value is not None and value >= expected): return False
        if operator == "$ne" and value == expected: return False
        if operator == "$exists" and ((value is not None) != bool(expected)): return False
    return True


def _sql_predicates(entity_type: type[Any], filters: dict[str, Any] | None) -> list[Any]:
    predicates: list[Any] = []
    for field, condition in (filters or {}).items():
        if field == "$or":
            predicates.append(or_(*(and_(*_sql_predicates(entity_type, item)) for item in condition)))
            continue
        column = getattr(entity_type, field)
        if isinstance(condition, dict) and any(str(key).startswith("$") for key in condition):
            for operator, value in condition.items():
                if operator == "$in": predicates.append(column.in_(value))
                elif operator == "$lt": predicates.append(column < value)
                elif operator == "$lte": predicates.append(column <= value)
                elif operator == "$gt": predicates.append(column > value)
                elif operator == "$gte": predicates.append(column >= value)
                elif operator == "$ne": predicates.append(column != value)
                elif operator == "$exists": predicates.append(column.is_not(None) if value else column.is_(None))
                else: raise ValueError(f"Unsupported persistence filter: {operator}")
        else:
            predicates.append(column.is_(None) if condition is None else column == condition)
    return predicates


class SQLAlchemyRepository:
    """Local and PostgreSQL adapter; SQLAlchemy stays inside this adapter."""

    def __init__(self, factory: sessionmaker[Session]):
        self.factory = factory

    def check_connection(self) -> None:
        with self.factory() as session:
            session.execute(select(1))

    def get(self, entity_type: type[Entity], key: Any) -> Entity | None:
        with self.factory() as session: return session.get(entity_type, key)

    def find_one(self, entity_type: type[Entity], filters: dict[str, Any]) -> Entity | None:
        with self.factory() as session: return session.scalar(select(entity_type).where(*_sql_predicates(entity_type, filters)).limit(1))

    def find_many(self, entity_type: type[Entity], filters: dict[str, Any] | None = None, *, sort: tuple[str, int] | None = None, limit: int | None = None, offset: int = 0) -> list[Entity]:
        query = select(entity_type).where(*_sql_predicates(entity_type, filters))
        if sort: query = query.order_by(getattr(entity_type, sort[0]).desc() if sort[1] < 0 else getattr(entity_type, sort[0]).asc())
        if limit is not None: query = query.limit(limit)
        if offset: query = query.offset(offset)
        with self.factory() as session: return list(session.scalars(query).all())

    def insert_many(self, entities: list[object]) -> None:
        if not entities: return
        try:
            with self.factory.begin() as session: session.add_all(entities)
        except IntegrityError as exc:
            raise PersistenceConflict from exc

    def update_one(self, entity_type: type[Entity], filters: dict[str, Any], values: dict[str, Any], *, increments: dict[str, int] | None = None) -> bool:
        update_values: dict[str, Any] = dict(values)
        for name, increment in (increments or {}).items(): update_values[name] = getattr(entity_type, name) + increment
        with self.factory.begin() as session:
            result = session.execute(update(entity_type).where(*_sql_predicates(entity_type, filters)).values(**update_values))
            return result.rowcount == 1

    def delete_one(self, entity_type: type[Entity], filters: dict[str, Any]) -> bool:
        return self.delete_many(entity_type, filters) == 1

    def delete_many(self, entity_type: type[Entity], filters: dict[str, Any]) -> int:
        with self.factory.begin() as session:
            result = session.execute(delete(entity_type).where(*_sql_predicates(entity_type, filters)))
            return int(result.rowcount or 0)

    def count(self, entity_type: type[Entity], filters: dict[str, Any] | None = None) -> int:
        with self.factory() as session: return int(session.scalar(select(func.count()).select_from(entity_type).where(*_sql_predicates(entity_type, filters))) or 0)

    def claim_operation(self, now: Any, lease_until: Any) -> str | None:
        with self.factory.begin() as session:
            session.execute(update(Operation).where(Operation.status == "running", Operation.lease_expires_at.is_not(None), Operation.lease_expires_at <= now, Operation.attempt_count >= Operation.max_attempts).values(status="failed", finished_at=now, lease_expires_at=None, next_attempt_at=None, error_summary="Worker lease expired after the maximum attempts."))
            ready = (Operation.status == "pending") & (Operation.next_attempt_at.is_(None) | (Operation.next_attempt_at <= now))
            expired = (Operation.status == "running") & Operation.lease_expires_at.is_not(None) & (Operation.lease_expires_at <= now) & (Operation.attempt_count < Operation.max_attempts)
            operation_id = session.scalar(select(Operation.id).where(ready | expired).order_by(Operation.created_at).limit(1))
            if operation_id is None: return None
            claimed = session.execute(update(Operation).where(Operation.id == operation_id, ((Operation.status == "pending") & ((Operation.next_attempt_at.is_(None)) | (Operation.next_attempt_at <= now))) | ((Operation.status == "running") & Operation.lease_expires_at.is_not(None) & (Operation.lease_expires_at <= now) & (Operation.attempt_count < Operation.max_attempts))).values(status="running", attempt_count=Operation.attempt_count + 1, lease_expires_at=lease_until, finished_at=None, error_summary=None))
            return operation_id if claimed.rowcount == 1 else None

    def complete_operation(self, operation_id: str, memories: list[Memory], embeddings: list[MemoryEmbedding], finished_at: Any) -> bool:
        with self.factory.begin() as session:
            operation = session.get(Operation, operation_id)
            if operation is None or operation.status != "running": return False
            session.add_all([*memories, *embeddings])
            operation.status = "succeeded"
            operation.finished_at = finished_at
            operation.error_summary = None
            operation.next_attempt_at = None
            operation.lease_expires_at = None
            return True


class MongoRepository:
    """Atlas document adapter with the same entity-level contract."""

    def __init__(self, uri: str, database_name: str):
        try:
            from pymongo import MongoClient
            from pymongo.server_api import ServerApi
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install pymongo to use MongoDB persistence") from exc
        self.client = MongoClient(uri, server_api=ServerApi("1"), serverSelectionTimeoutMS=5000, appname="AgenticMemory")
        self.db = self.client[database_name]
        self._collections = {model: self.db[model.__tablename__] for model in _ENTITY_TYPES}
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self._collections[APIKey].create_index("key_hash", unique=True)
        self._collections[APIKey].create_index("key_prefix")
        self._collections[APIKey].create_index("tenant_id")
        self._collections[Episode].create_index("id", unique=True)
        self._collections[Episode].create_index([("tenant_id", 1), ("idempotency_key", 1)], unique=True, partialFilterExpression={"idempotency_key": {"$type": "string"}})
        self._collections[Episode].create_index([("tenant_id", 1), ("user_id", 1), ("created_at", -1)])
        self._collections[Memory].create_index("id", unique=True)
        self._collections[Memory].create_index([("tenant_id", 1), ("user_id", 1), ("memory_type", 1), ("status", 1)])
        self._collections[Memory].create_index("episode_id")
        self._collections[MemoryEmbedding].create_index("memory_id", unique=True)
        self._collections[Operation].create_index("id", unique=True)
        self._collections[Operation].create_index([("status", 1), ("next_attempt_at", 1), ("created_at", 1)])
        self._collections[TenantLLMProfile].create_index("tenant_id", unique=True)

    @staticmethod
    def _document(entity: object) -> dict[str, Any]:
        mapper = entity.__mapper__
        data = {attribute.key: getattr(entity, attribute.key) for attribute in mapper.column_attrs}
        for attribute in mapper.column_attrs:
            attribute_name = attribute.key
            column = attribute.columns[0]
            if attribute_name not in data:
                continue
            if data[attribute_name] is None and column.default is not None:
                default = column.default.arg
                data[attribute_name] = _evaluate_column_default(default)
                setattr(entity, attribute_name, data[attribute_name])
        primary = entity.__mapper__.primary_key[0].key
        data["_id"] = data[primary]
        return data

    @staticmethod
    def _entity(entity_type: type[Entity], document: dict[str, Any]) -> Entity:
        document.pop("_id", None)
        return entity_type(**document)

    @classmethod
    def _filter(cls, filters: dict[str, Any] | None) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for field, condition in (filters or {}).items():
            if field == "$or":
                result[field] = [cls._filter(item) for item in condition]
                continue
            if field == "id": field = "_id"
            result[field] = condition
        return result

    def check_connection(self) -> None:
        self.client.admin.command("ping")

    def close(self) -> None:
        self.client.close()

    def get(self, entity_type: type[Entity], key: Any) -> Entity | None:
        document = self._collections[entity_type].find_one({"_id": key})
        return self._entity(entity_type, document) if document else None

    def find_one(self, entity_type: type[Entity], filters: dict[str, Any]) -> Entity | None:
        document = self._collections[entity_type].find_one(self._filter(filters))
        return self._entity(entity_type, document) if document else None

    def find_many(self, entity_type: type[Entity], filters: dict[str, Any] | None = None, *, sort: tuple[str, int] | None = None, limit: int | None = None, offset: int = 0) -> list[Entity]:
        cursor = self._collections[entity_type].find(self._filter(filters))
        if sort: cursor = cursor.sort(sort[0], sort[1])
        if offset: cursor = cursor.skip(offset)
        if limit is not None: cursor = cursor.limit(limit)
        return [self._entity(entity_type, doc) for doc in cursor]

    def insert_many(self, entities: list[object]) -> None:
        if not entities: return
        from pymongo.errors import DuplicateKeyError
        try:
            groups: dict[type[Any], list[dict[str, Any]]] = {}
            for entity in entities: groups.setdefault(type(entity), []).append(self._document(entity))
            with self.client.start_session() as mongo_session:
                with mongo_session.start_transaction():
                    for entity_type, documents in groups.items(): self._collections[entity_type].insert_many(documents, session=mongo_session)
        except DuplicateKeyError as exc:
            raise PersistenceConflict from exc

    def update_one(self, entity_type: type[Entity], filters: dict[str, Any], values: dict[str, Any], *, increments: dict[str, int] | None = None) -> bool:
        update_doc: dict[str, Any] = {}
        if values: update_doc["$set"] = values
        if increments: update_doc["$inc"] = increments
        result = self._collections[entity_type].update_one(self._filter(filters), update_doc)
        return result.matched_count == 1

    def delete_one(self, entity_type: type[Entity], filters: dict[str, Any]) -> bool:
        return self._collections[entity_type].delete_one(self._filter(filters)).deleted_count == 1

    def delete_many(self, entity_type: type[Entity], filters: dict[str, Any]) -> int:
        return int(self._collections[entity_type].delete_many(self._filter(filters)).deleted_count)

    def count(self, entity_type: type[Entity], filters: dict[str, Any] | None = None) -> int:
        return int(self._collections[entity_type].count_documents(self._filter(filters)))

    def claim_operation(self, now: Any, lease_until: Any) -> str | None:
        from pymongo import ReturnDocument
        operations = self._collections[Operation]
        operations.update_many({"status": "running", "lease_expires_at": {"$lte": now}, "$expr": {"$gte": ["$attempt_count", "$max_attempts"]}}, {"$set": {"status": "failed", "finished_at": now, "lease_expires_at": None, "next_attempt_at": None, "error_summary": "Worker lease expired after the maximum attempts."}})
        candidate = operations.find_one_and_update({"$or": [{"status": "pending", "$or": [{"next_attempt_at": None}, {"next_attempt_at": {"$lte": now}}]}, {"status": "running", "lease_expires_at": {"$lte": now}, "$expr": {"$lt": ["$attempt_count", "$max_attempts"]}}]}, {"$set": {"status": "running", "lease_expires_at": lease_until, "finished_at": None, "error_summary": None}, "$inc": {"attempt_count": 1}}, sort=[("created_at", 1)], return_document=ReturnDocument.AFTER)
        return str(candidate["_id"]) if candidate else None

    def complete_operation(self, operation_id: str, memories: list[Memory], embeddings: list[MemoryEmbedding], finished_at: Any) -> bool:
        with self.client.start_session() as mongo_session:
            with mongo_session.start_transaction():
                operation = self._collections[Operation].find_one({"_id": operation_id, "status": "running"}, session=mongo_session)
                if operation is None: return False
                entities: list[object] = [*memories, *embeddings]
                groups: dict[type[Any], list[dict[str, Any]]] = {}
                for entity in entities: groups.setdefault(type(entity), []).append(self._document(entity))
                for entity_type, documents in groups.items(): self._collections[entity_type].insert_many(documents, session=mongo_session)
                self._collections[Operation].update_one({"_id": operation_id, "status": "running"}, {"$set": {"status": "succeeded", "finished_at": finished_at, "error_summary": None, "next_attempt_at": None, "lease_expires_at": None}}, session=mongo_session)
                return True


@lru_cache(maxsize=1)
def get_repository() -> PersistenceRepository:
    import os
    from agentic_memory.database import SessionFactory
    provider = os.getenv("PERSISTENCE_PROVIDER", "sqlalchemy").strip().casefold()
    if provider in {"sqlalchemy", "sqlite", "postgresql"}:
        return SQLAlchemyRepository(SessionFactory)
    if provider != "mongodb":
        raise RuntimeError("PERSISTENCE_PROVIDER must be 'sqlalchemy' or 'mongodb'")
    from agentic_memory.config import get_mongo_connection
    uri, database = get_mongo_connection()
    return MongoRepository(uri, database)
