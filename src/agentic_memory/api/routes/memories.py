from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from agentic_memory.api.auth import authenticated_tenant
from agentic_memory.api.schemas.memories import (
    MemoryCreateRequest,
    MemoryResponse,
    MemoryScope,
    MemorySearchItem,
    MemorySearchRequest,
    MemorySearchResponse,
)
from agentic_memory.persistence import PersistenceConflict, PersistenceRepository, get_repository
from agentic_memory.memory.embeddings import embedding_provider_dependency
from agentic_memory.memory.retrieval import (
    lexical_search,
    reciprocal_rank_fusion,
    semantic_search,
)
from agentic_memory.memory.vector_store import (
    delete_vectors,
    get_vector_store_provider,
    get_embedding_identity,
    metadata_for_memory,
    upsert_documents,
)
from agentic_memory.models import Episode, Memory, MemoryEmbedding

router = APIRouter(prefix="/v1/memories", tags=["memories"])


def _scope_filter(scope: MemoryScope, tenant_id: str) -> dict[str, str]:
    filters = {"tenant_id": tenant_id}
    if scope.user_id is not None:
        filters["user_id"] = scope.user_id
    if scope.agent_id is not None:
        filters["agent_id"] = scope.agent_id
    if scope.session_id is not None:
        filters["session_id"] = scope.session_id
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
    repository: PersistenceRepository = Depends(get_repository),
) -> MemoryResponse:
    if request.episode_id is not None:
        episode = repository.get(Episode, request.episode_id)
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

    pinecone = get_vector_store_provider() == "pinecone"
    embedding_provider = None
    if pinecone:
        model, dimensions = get_embedding_identity()
        vector = None
    else:
        try:
            embedding_provider = embedding_provider_dependency()
            vector = embedding_provider.embed_documents([request.content.strip()])[0]
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Memory embedding provider is temporarily unavailable",
            ) from exc
        model, dimensions = embedding_provider.model, embedding_provider.dimensions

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
    if pinecone:
        try:
            upsert_documents(
                tenant_id=tenant_id,
                records=[{"id": memory.id, "content": memory.content, "metadata": metadata_for_memory(memory, model)}],
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Memory vector store is temporarily unavailable",
            ) from exc
    try:
        repository.insert_many([
            memory,
            MemoryEmbedding(
                memory_id=memory.id, tenant_id=tenant_id,
                model=model, dimensions=dimensions,
                embedding=None if pinecone else vector,
            ),
        ])
    except PersistenceConflict as exc:
        raise HTTPException(status_code=409, detail="Memory could not be saved") from exc
    return _to_response(memory)


@router.post("/search", response_model=MemorySearchResponse)
def search_memories(
    request: MemorySearchRequest,
    tenant_id: str = Depends(authenticated_tenant),
    repository: PersistenceRepository = Depends(get_repository),
) -> MemorySearchResponse:
    candidate_limit = min(200, request.limit * 4)
    lexical_hits = (
        lexical_search(
            repository,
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
            pinecone = get_vector_store_provider() == "pinecone"
            if pinecone:
                model, query_vector = get_embedding_identity()[0], None
            else:
                embedding_provider = embedding_provider_dependency()
                model, query_vector = embedding_provider.model, embedding_provider.embed_query(request.query)
            semantic_hits = semantic_search(
                repository,
                query=request.query,
                query_vector=query_vector,
                model=model,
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
    repository: PersistenceRepository = Depends(get_repository),
) -> MemoryResponse:
    scope = _scope_from_query(user_id, agent_id, session_id)
    memory = repository.find_one(Memory, {"id": memory_id, **_scope_filter(scope, tenant_id)})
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
    repository: PersistenceRepository = Depends(get_repository),
) -> Response:
    scope = _scope_from_query(user_id, agent_id, session_id)
    memory = repository.find_one(Memory, {"id": memory_id, **_scope_filter(scope, tenant_id)})
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    try:
        delete_vectors(tenant_id=tenant_id, memory_ids=[memory_id])
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory vector store is temporarily unavailable",
        ) from exc
    repository.delete_one(MemoryEmbedding, {"memory_id": memory_id, "tenant_id": tenant_id})
    repository.delete_one(Memory, {"id": memory_id, "tenant_id": tenant_id})
    return Response(status_code=status.HTTP_204_NO_CONTENT)
