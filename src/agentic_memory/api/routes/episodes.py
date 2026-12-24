from base64 import urlsafe_b64decode, urlsafe_b64encode
from datetime import datetime, timedelta, timezone
import hashlib
import json
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from sqlalchemy import and_, delete, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from agentic_memory.api.auth import authenticated_tenant
from agentic_memory.api.schemas.episodes import (
    EpisodeCreateRequest,
    EpisodeIngestResponse,
    EpisodeResponse,
    OperationListResponse,
    OperationResponse,
)
from agentic_memory.api.schemas.memories import MemoryScope
from agentic_memory.database import get_db_session
from agentic_memory.config import get_episode_retention_days
from agentic_memory.models import Episode, Memory, Operation
from agentic_memory.memory.vector_store import delete_vectors

router = APIRouter(prefix="/v1", tags=["episodes"])


@router.get("/episodes/{episode_id}", response_model=EpisodeResponse)
def get_episode(
    episode_id: str,
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> EpisodeResponse:
    """Return an episode and its source text only within the authenticated tenant."""
    episode = session.scalar(
        select(Episode).where(Episode.id == episode_id, Episode.tenant_id == tenant_id)
    )
    if episode is None:
        raise HTTPException(status_code=404, detail="Episode not found")
    return EpisodeResponse(
        id=episode.id,
        scope=MemoryScope(
            user_id=episode.user_id,
            agent_id=episode.agent_id,
            session_id=episode.session_id,
        ),
        source=episode.source,
        content=episode.content,
        occurred_at=episode.occurred_at,
        expires_at=episode.expires_at,
        created_at=episode.created_at,
        metadata=episode.attributes,
    )


def _encode_operation_cursor(operation: Operation) -> str:
    created_at = operation.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    raw = json.dumps(
        {"created_at": created_at.isoformat(), "id": operation.id},
        separators=(",", ":"),
    ).encode()
    return urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_operation_cursor(cursor: str) -> tuple[datetime, str]:
    try:
        payload = json.loads(urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
        created_at = datetime.fromisoformat(payload["created_at"])
        operation_id = payload["id"]
        if created_at.tzinfo is None or not isinstance(operation_id, str):
            raise ValueError
        return created_at, operation_id
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Invalid operation cursor") from exc


def _operation_response(operation: Operation) -> OperationResponse:
    return OperationResponse(
        id=operation.id,
        episode_id=operation.episode_id,
        status=operation.status,
        created_at=operation.created_at,
        finished_at=operation.finished_at,
        error_summary=operation.error_summary,
        attempt_count=operation.attempt_count,
        max_attempts=operation.max_attempts,
        next_attempt_at=operation.next_attempt_at,
    )


@router.post(
    "/episodes",
    response_model=EpisodeIngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_episode(
    request: EpisodeCreateRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", min_length=1, max_length=128),
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> EpisodeIngestResponse:
    request_hash = hashlib.sha256(
        json.dumps(request.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if idempotency_key is not None:
        existing = session.scalar(
            select(Episode).where(
                Episode.tenant_id == tenant_id,
                Episode.idempotency_key == idempotency_key,
            )
        )
        if existing is not None:
            if existing.request_hash != request_hash:
                raise HTTPException(
                    status_code=409,
                    detail="Idempotency-Key was already used with a different request",
                )
            operation = session.scalar(
                select(Operation).where(
                    Operation.episode_id == existing.id,
                    Operation.tenant_id == tenant_id,
                )
            )
            if operation is None:
                raise HTTPException(status_code=409, detail="Original operation is unavailable")
            return EpisodeIngestResponse(
                episode_id=existing.id, operation_id=operation.id, status=operation.status
            )
    now = datetime.now(timezone.utc)
    occurred_at = request.occurred_at or now
    if occurred_at.tzinfo is None:
        occurred_at = occurred_at.replace(tzinfo=timezone.utc)
    else:
        occurred_at = occurred_at.astimezone(timezone.utc)
    expires_at = request.expires_at
    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    elif expires_at is not None:
        expires_at = expires_at.astimezone(timezone.utc)

    if expires_at is not None and expires_at <= occurred_at:
        raise HTTPException(
            status_code=422,
            detail="expires_at must be later than occurred_at",
        )
    if expires_at is None:
        retention_days = get_episode_retention_days()
        if retention_days:
            expires_at = now + timedelta(days=retention_days)

    episode_id = str(uuid4())
    operation_id = str(uuid4())
    episode = Episode(
        id=episode_id,
        tenant_id=tenant_id,
        user_id=request.scope.user_id,
        agent_id=request.scope.agent_id,
        session_id=request.scope.session_id,
        source=request.source,
        content=request.content,
        occurred_at=occurred_at,
        expires_at=expires_at,
        idempotency_key=idempotency_key,
        request_hash=request_hash if idempotency_key is not None else None,
        attributes=request.metadata,
    )
    operation = Operation(
        id=operation_id,
        tenant_id=tenant_id,
        episode_id=episode_id,
        status="pending",
    )
    session.add_all([episode, operation])
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        # A concurrent request may have inserted the same idempotency key after
        # the lookup above. Re-read and return its result when the payload matches.
        if idempotency_key is not None:
            existing = session.scalar(
                select(Episode).where(
                    Episode.tenant_id == tenant_id,
                    Episode.idempotency_key == idempotency_key,
                )
            )
            if existing is not None and existing.request_hash == request_hash:
                operation = session.scalar(
                    select(Operation).where(Operation.episode_id == existing.id)
                )
                if operation is not None:
                    return EpisodeIngestResponse(
                        episode_id=existing.id, operation_id=operation.id, status=operation.status
                    )
        raise HTTPException(status_code=409, detail="Episode could not be saved") from exc

    return EpisodeIngestResponse(
        episode_id=episode_id,
        operation_id=operation_id,
        status="pending",
    )


@router.get("/operations/{operation_id}", response_model=OperationResponse)
def get_operation(
    operation_id: str,
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> OperationResponse:
    operation = session.scalar(
        select(Operation).where(
            Operation.id == operation_id,
            Operation.tenant_id == tenant_id,
        )
    )
    if operation is None:
        raise HTTPException(status_code=404, detail="Operation not found")
    return _operation_response(operation)


@router.get("/operations", response_model=OperationListResponse)
def list_operations(
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None, max_length=512),
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> OperationListResponse:
    statement = select(Operation).where(Operation.tenant_id == tenant_id)
    if cursor is not None:
        cursor_created_at, cursor_id = _decode_operation_cursor(cursor)
        statement = statement.where(
            or_(
                Operation.created_at < cursor_created_at,
                and_(Operation.created_at == cursor_created_at, Operation.id < cursor_id),
            )
        )
    operations = list(
        session.scalars(
            statement.order_by(Operation.created_at.desc(), Operation.id.desc()).limit(limit + 1)
        )
    )
    has_more = len(operations) > limit
    page = operations[:limit]
    next_cursor = _encode_operation_cursor(page[-1]) if has_more and page else None
    return OperationListResponse(
        items=[_operation_response(operation) for operation in page],
        next_cursor=next_cursor,
    )


@router.delete("/operations/{operation_id}", status_code=status.HTTP_204_NO_CONTENT)
def cancel_operation(
    operation_id: str,
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> Response:
    now = datetime.now(timezone.utc)
    result = session.execute(
        update(Operation)
        .where(
            Operation.id == operation_id,
            Operation.tenant_id == tenant_id,
            Operation.status == "pending",
        )
        .values(
            status="cancelled",
            finished_at=now,
            next_attempt_at=None,
            lease_expires_at=None,
            error_summary="Cancelled before processing.",
        )
    )
    session.commit()
    if result.rowcount == 1:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    operation = session.scalar(
        select(Operation).where(
            Operation.id == operation_id,
            Operation.tenant_id == tenant_id,
        )
    )
    if operation is None:
        raise HTTPException(status_code=404, detail="Operation not found")
    raise HTTPException(
        status_code=409,
        detail="Only pending operations can be cancelled; processing cannot be interrupted",
    )


@router.delete("/episodes/{episode_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_episode(
    episode_id: str,
    user_id: str | None = Query(default=None, min_length=1, max_length=256),
    agent_id: str | None = Query(default=None, min_length=1, max_length=256),
    session_id: str | None = Query(default=None, min_length=1, max_length=256),
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> Response:
    if not any((user_id, agent_id, session_id)):
        raise HTTPException(
            status_code=422,
            detail="Provide at least one of user_id, agent_id, or session_id",
        )
    filters: list[object] = [Episode.tenant_id == tenant_id]
    if user_id is not None:
        filters.append(Episode.user_id == user_id)
    if agent_id is not None:
        filters.append(Episode.agent_id == agent_id)
    if session_id is not None:
        filters.append(Episode.session_id == session_id)
    episode = session.scalar(select(Episode).where(Episode.id == episode_id, *filters))
    if episode is None:
        raise HTTPException(status_code=404, detail="Episode not found")
    memory_ids = list(session.scalars(select(Memory.id).where(Memory.episode_id == episode.id)))
    try:
        delete_vectors(tenant_id=tenant_id, memory_ids=memory_ids)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory vector store is temporarily unavailable",
        ) from exc
    session.execute(delete(Memory).where(Memory.episode_id == episode.id))
    session.delete(episode)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
