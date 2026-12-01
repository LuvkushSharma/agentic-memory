from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from agentic_memory.api.auth import authenticated_tenant
from agentic_memory.api.schemas.episodes import (
    EpisodeCreateRequest,
    EpisodeIngestResponse,
    OperationResponse,
)
from agentic_memory.database import get_db_session
from agentic_memory.models import Episode, Operation

router = APIRouter(prefix="/v1", tags=["episodes"])


@router.post(
    "/episodes",
    response_model=EpisodeIngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_episode(
    request: EpisodeCreateRequest,
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> EpisodeIngestResponse:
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
