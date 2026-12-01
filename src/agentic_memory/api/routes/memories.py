import re
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import case, func, literal, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from agentic_memory.api.auth import authenticated_tenant
from agentic_memory.api.schemas.memories import (
    MemoryCreateRequest,
    MemoryResponse,
    MemoryScope,
    MemorySearchItem,
    MemorySearchRequest,
    MemorySearchResponse,
)
from agentic_memory.database import get_db_session
from agentic_memory.models import Episode, Memory

router = APIRouter(prefix="/v1/memories", tags=["memories"])


def _scope_filters(scope: MemoryScope, tenant_id: str) -> list[object]:
    filters: list[object] = [Memory.tenant_id == tenant_id]
    if scope.user_id is not None:
        filters.append(Memory.user_id == scope.user_id)
    if scope.agent_id is not None:
        filters.append(Memory.agent_id == scope.agent_id)
    if scope.session_id is not None:
        filters.append(Memory.session_id == scope.session_id)
    return filters


def _scope_from_query(
    user_id: str | None,
    agent_id: str | None,
    session_id: str | None,
) -> MemoryScope:
    if not any((user_id, agent_id, session_id)):
        raise HTTPException(
            status_code=422,
            detail="Provide at least one of user_id, agent_id, or session_id",
        )
    return MemoryScope(user_id=user_id, agent_id=agent_id, session_id=session_id)


def _to_response(memory: Memory) -> MemoryResponse:
    return MemoryResponse(
        id=memory.id,
        scope=MemoryScope(
            user_id=memory.user_id,
            agent_id=memory.agent_id,
            session_id=memory.session_id,
        ),
        memory_type=memory.memory_type,  # type: ignore[arg-type]
        content=memory.content,
        episode_id=memory.episode_id,
        confidence=memory.confidence,
        valid_from=memory.valid_from,
        valid_until=memory.valid_until,
        status=memory.status,
        created_at=memory.created_at,
        updated_at=memory.updated_at,
        metadata=memory.attributes,
    )


@router.post("", response_model=MemoryResponse, status_code=status.HTTP_201_CREATED)
def create_memory(
    request: MemoryCreateRequest,
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> MemoryResponse:
    if request.episode_id is not None:
        episode = session.get(Episode, request.episode_id)
        if episode is None or episode.tenant_id != tenant_id:
            raise HTTPException(status_code=404, detail="Source episode not found")
        if any(
            getattr(episode, key) != expected
            for key, expected in (
                ("user_id", request.scope.user_id),
                ("agent_id", request.scope.agent_id),
                ("session_id", request.scope.session_id),
            )
        ):
            raise HTTPException(status_code=422, detail="Memory scope must match source episode")

    memory = Memory(
        id=str(uuid4()),
        tenant_id=tenant_id,
        user_id=request.scope.user_id,
        agent_id=request.scope.agent_id,
        session_id=request.scope.session_id,
        episode_id=request.episode_id,
        memory_type=request.memory_type,
        content=request.content.strip(),
        confidence=request.confidence,
        valid_from=request.valid_from,
        valid_until=request.valid_until,
        attributes=request.metadata,
    )
    session.add(memory)
    try:
        session.commit()
        session.refresh(memory)
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail="Memory could not be saved") from exc
    return _to_response(memory)


@router.post("/search", response_model=MemorySearchResponse)
def search_memories(
    request: MemorySearchRequest,
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> MemorySearchResponse:
    tokens = list(dict.fromkeys(re.findall(r"\w+", request.query.casefold())))[:12]
    if not tokens:
        return MemorySearchResponse(query=request.query, results=[])

    escaped_tokens = [
        token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        for token in tokens
    ]
    term_filters = [
        func.lower(Memory.content).like(f"%{token}%", escape="\\")
        for token in escaped_tokens
    ]
    score_expression = literal(0)
    for term_filter in term_filters:
        score_expression = score_expression + case((term_filter, 1), else_=0)

    now = datetime.now(timezone.utc)
    filters = [
        *_scope_filters(request.scope, tenant_id),
        Memory.status == "active",
        or_(Memory.valid_from.is_(None), Memory.valid_from <= now),
        or_(Memory.valid_until.is_(None), Memory.valid_until > now),
        or_(*term_filters),
    ]
    if request.memory_types:
        filters.append(Memory.memory_type.in_(request.memory_types))

    statement = (
        select(Memory, score_expression.label("score"))
        .where(*filters)
        .order_by(score_expression.desc(), Memory.created_at.desc())
        .limit(request.limit)
    )
    rows = session.execute(statement).all()
    results = [
        MemorySearchItem(**_to_response(memory).model_dump(), score=float(score))
        for memory, score in rows
    ]
    return MemorySearchResponse(query=request.query, results=results)


@router.get("/{memory_id}", response_model=MemoryResponse)
def get_memory(
    memory_id: str,
    user_id: str | None = Query(default=None, min_length=1, max_length=256),
    agent_id: str | None = Query(default=None, min_length=1, max_length=256),
    session_id: str | None = Query(default=None, min_length=1, max_length=256),
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> MemoryResponse:
    scope = _scope_from_query(user_id, agent_id, session_id)
    memory = session.scalar(
        select(Memory).where(Memory.id == memory_id, *_scope_filters(scope, tenant_id))
    )
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return _to_response(memory)


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_memory(
    memory_id: str,
    user_id: str | None = Query(default=None, min_length=1, max_length=256),
    agent_id: str | None = Query(default=None, min_length=1, max_length=256),
    session_id: str | None = Query(default=None, min_length=1, max_length=256),
    tenant_id: str = Depends(authenticated_tenant),
    session: Session = Depends(get_db_session),
) -> Response:
    scope = _scope_from_query(user_id, agent_id, session_id)
    memory = session.scalar(
        select(Memory).where(Memory.id == memory_id, *_scope_filters(scope, tenant_id))
    )
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    session.delete(memory)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
