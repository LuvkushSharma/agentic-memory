"""Tenant-scoped lexical, vector, and reciprocal-rank-fusion retrieval."""

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import case, func, literal, or_, select
from sqlalchemy.orm import Session

from agentic_memory.api.schemas.memories import MemoryScope, MemoryType
from agentic_memory.models import Memory, MemoryEmbedding
from agentic_memory.memory.vector_store import get_vector_store_provider, query_vectors

RRF_CONSTANT = 60


@dataclass(frozen=True)
class SearchHit:
    memory: Memory
    score: float


def _filters(
    scope: MemoryScope,
    tenant_id: str,
    memory_types: list[MemoryType] | None,
) -> list[object]:
    now = datetime.now(timezone.utc)
    filters: list[object] = [
        Memory.tenant_id == tenant_id,
        Memory.status == "active",
        or_(Memory.valid_from.is_(None), Memory.valid_from <= now),
        or_(Memory.valid_until.is_(None), Memory.valid_until > now),
    ]
    if scope.user_id is not None:
        filters.append(Memory.user_id == scope.user_id)
    if scope.agent_id is not None:
        filters.append(Memory.agent_id == scope.agent_id)
    if scope.session_id is not None:
        filters.append(Memory.session_id == scope.session_id)
    if memory_types:
        filters.append(Memory.memory_type.in_(memory_types))
    return filters


def lexical_search(
    session: Session,
    *,
    query: str,
    scope: MemoryScope,
    tenant_id: str,
    memory_types: list[MemoryType] | None,
    limit: int,
) -> list[SearchHit]:
    tokens = list(dict.fromkeys(re.findall(r"\w+", query.casefold())))[:12]
    if not tokens:
        return []
    escaped = [token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") for token in tokens]
    term_filters = [
        func.lower(Memory.content).like(f"%{token}%", escape="\\") for token in escaped
    ]
    score = literal(0)
    for term in term_filters:
        score = score + case((term, 1), else_=0)
    rows = session.execute(
        select(Memory, score.label("score"))
        .where(*_filters(scope, tenant_id, memory_types), or_(*term_filters))
        .order_by(score.desc(), Memory.created_at.desc())
        .limit(limit)
    ).all()
    return [SearchHit(memory=memory, score=float(score_value)) for memory, score_value in rows]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return -1.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return -1.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def semantic_search(
    session: Session,
    *,
    query_vector: list[float],
    model: str,
    scope: MemoryScope,
    tenant_id: str,
    memory_types: list[MemoryType] | None,
    limit: int,
) -> list[SearchHit]:
    if get_vector_store_provider() == "pinecone":
        matches = query_vectors(
            tenant_id=tenant_id,
            vector=query_vector,
            model=model,
            scope=scope,
            memory_types=memory_types,
            limit=limit,
        )
        if not matches:
            return []
        ids = [memory_id for memory_id, _score in matches]
        rows = session.execute(
            select(Memory)
            .join(MemoryEmbedding, MemoryEmbedding.memory_id == Memory.id)
            .where(
                *_filters(scope, tenant_id, memory_types),
                Memory.id.in_(ids),
                MemoryEmbedding.tenant_id == tenant_id,
                MemoryEmbedding.model == model,
                MemoryEmbedding.dimensions == len(query_vector),
            )
        ).scalars().all()
        memories = {memory.id: memory for memory in rows}
        return [
            SearchHit(memory=memories[memory_id], score=score)
            for memory_id, score in matches
            if memory_id in memories
        ]

    filters = [
        *_filters(scope, tenant_id, memory_types),
        MemoryEmbedding.tenant_id == tenant_id,
        MemoryEmbedding.model == model,
        MemoryEmbedding.dimensions == len(query_vector),
    ]
    rows = session.execute(
        select(Memory, MemoryEmbedding.embedding)
        .join(MemoryEmbedding, MemoryEmbedding.memory_id == Memory.id)
        .where(*filters)
    ).all()
    ranked = [
        SearchHit(memory=memory, score=_cosine_similarity(query_vector, vector))
        for memory, vector in rows
        if vector is not None
    ]
    ranked.sort(key=lambda hit: (hit.score, hit.memory.created_at), reverse=True)
    return ranked[:limit]


def reciprocal_rank_fusion(
    rankings: list[list[SearchHit]], *, limit: int
) -> list[SearchHit]:
    """Combine rankings without assuming lexical and cosine scores share a scale."""
    scores: dict[str, float] = {}
    memories: dict[str, Memory] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            memory_id = hit.memory.id
            memories[memory_id] = hit.memory
            scores[memory_id] = scores.get(memory_id, 0.0) + 1.0 / (
                RRF_CONSTANT + rank
            )
    hits = [SearchHit(memory=memories[memory_id], score=score) for memory_id, score in scores.items()]
    hits.sort(key=lambda hit: (hit.score, hit.memory.created_at), reverse=True)
    return hits[:limit]
