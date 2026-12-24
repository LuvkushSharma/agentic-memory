from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select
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
from agentic_memory.memory.embeddings import embedding_provider_dependency
from agentic_memory.memory.retrieval import (
    lexical_search,
    reciprocal_rank_fusion,
    semantic_search,
)
from agentic_memory.memory.vector_store import (
    delete_vectors,
    get_vector_store_provider,
    metadata_for_memory,
    upsert_vectors,
)
from agentic_memory.models import Episode, Memory, MemoryEmbedding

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

    try:
        embedding_provider = embedding_provider_dependency()
        vector = embedding_provider.embed_documents([request.content.strip()])[0]
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory embedding provider is temporarily unavailable",
        ) from exc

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
    session.add_all(
        [
            memory,
            MemoryEmbedding(
                memory_id=memory.id,
                tenant_id=tenant_id,
                model=embedding_provider.model,
                dimensions=embedding_provider.dimensions,
                embedding=vector if get_vector_store_provider() == "local" else None,
            ),
        ]
    )
    if get_vector_store_provider() == "pinecone":
        try:
            upsert_vectors(
                tenant_id=tenant_id,
                records=[{"id": memory.id, "metadata": metadata_for_memory(memory, embedding_provider.model)}],
                vectors=[vector],
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Memory vector store is temporarily unavailable",
            ) from exc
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
    candidate_limit = min(200, request.limit * 4)
    lexical_hits = (
        lexical_search(
            session,
            query=request.query,
            scope=request.scope,
            tenant_id=tenant_id,
            memory_types=request.memory_types,
            limit=candidate_limit,
        )
        if request.mode in {"lexical", "hybrid"}
        else []
    )
    semantic_hits = []
    if request.mode in {"semantic", "hybrid"}:
        try:
            embedding_provider = embedding_provider_dependency()
            query_vector = embedding_provider.embed_query(request.query)
            semantic_hits = semantic_search(
                session,
                query_vector=query_vector,
                model=embedding_provider.model,
                scope=request.scope,
                tenant_id=tenant_id,
                memory_types=request.memory_types,
                limit=candidate_limit,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Semantic search provider is temporarily unavailable",
            ) from exc

    if request.mode == "lexical":
        hits = lexical_hits[: request.limit]
    elif request.mode == "semantic":
        hits = semantic_hits[: request.limit]
    else:
        hits = reciprocal_rank_fusion(
            [lexical_hits, semantic_hits], limit=request.limit
        )
    results = [
        MemorySearchItem(**_to_response(hit.memory).model_dump(), score=hit.score)
        for hit in hits
    ]
    return MemorySearchResponse(
        query=request.query,
        retrieval_method=request.mode,
        results=results,
    )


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
    try:
        delete_vectors(tenant_id=tenant_id, memory_ids=[memory_id])
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory vector store is temporarily unavailable",
        ) from exc
    session.delete(memory)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
