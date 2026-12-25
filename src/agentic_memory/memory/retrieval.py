"""Tenant-scoped lexical, vector, and reciprocal-rank-fusion retrieval."""

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from agentic_memory.api.schemas.memories import MemoryScope, MemoryType
from agentic_memory.models import Memory, MemoryEmbedding
from agentic_memory.memory.vector_store import get_vector_store_provider, query_vectors
from agentic_memory.persistence import PersistenceRepository

RRF_CONSTANT = 60
MAX_LOCAL_CANDIDATES = 5000


@dataclass(frozen=True)
class SearchHit:
    memory: Memory
    score: float


def _in_scope(memory: Memory, scope: MemoryScope, tenant_id: str, memory_types: list[MemoryType] | None) -> bool:
    now = datetime.now(timezone.utc)
    if memory.tenant_id != tenant_id or memory.status != "active": return False
    if scope.user_id is not None and memory.user_id != scope.user_id: return False
    if scope.agent_id is not None and memory.agent_id != scope.agent_id: return False
    if scope.session_id is not None and memory.session_id != scope.session_id: return False
    if memory_types and memory.memory_type not in memory_types: return False
    if memory.valid_from is not None and memory.valid_from.replace(tzinfo=memory.valid_from.tzinfo or timezone.utc) > now: return False
    if memory.valid_until is not None and memory.valid_until.replace(tzinfo=memory.valid_until.tzinfo or timezone.utc) <= now: return False
    return True


def lexical_search(
    repository: PersistenceRepository,
    *, query: str, scope: MemoryScope, tenant_id: str,
    memory_types: list[MemoryType] | None, limit: int,
) -> list[SearchHit]:
    tokens = list(dict.fromkeys(re.findall(r"\w+", query.casefold())))[:12]
    if not tokens: return []
    records = repository.find_many(Memory, {"tenant_id": tenant_id}, sort=("created_at", -1), limit=MAX_LOCAL_CANDIDATES)
    hits: list[SearchHit] = []
    for memory in records:
        if not _in_scope(memory, scope, tenant_id, memory_types): continue
        score = sum(1 for token in tokens if token in memory.content.casefold())
        if score: hits.append(SearchHit(memory=memory, score=float(score)))
    hits.sort(key=lambda hit: (hit.score, hit.memory.created_at), reverse=True)
    return hits[:limit]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right): return -1.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm: return -1.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def semantic_search(
    repository: PersistenceRepository,
    *, query: str, query_vector: list[float] | None, model: str, scope: MemoryScope,
    tenant_id: str, memory_types: list[MemoryType] | None, limit: int,
) -> list[SearchHit]:
    if get_vector_store_provider() == "pinecone":
        matches = query_vectors(tenant_id=tenant_id, query=query, model=model, scope=scope, memory_types=memory_types, limit=limit)
        if not matches: return []
        ids = [memory_id for memory_id, _score in matches]
        rows = repository.find_many(Memory, {"tenant_id": tenant_id, "id": {"$in": ids}})
        memories = {memory.id: memory for memory in rows if _in_scope(memory, scope, tenant_id, memory_types)}
        embeddings = repository.find_many(MemoryEmbedding, {"tenant_id": tenant_id, "memory_id": {"$in": ids}, "model": model})
        valid_embedding_ids = {embedding.memory_id for embedding in embeddings}
        return [SearchHit(memory=memories[memory_id], score=score) for memory_id, score in matches if memory_id in memories and memory_id in valid_embedding_ids]

    if query_vector is None:
        return []
    records = repository.find_many(Memory, {"tenant_id": tenant_id}, sort=("created_at", -1), limit=MAX_LOCAL_CANDIDATES)
    memories = [memory for memory in records if _in_scope(memory, scope, tenant_id, memory_types)]
    if not memories: return []
    ids = [memory.id for memory in memories]
    embeddings = repository.find_many(MemoryEmbedding, {"tenant_id": tenant_id, "memory_id": {"$in": ids}, "model": model, "dimensions": len(query_vector)})
    vectors = {embedding.memory_id: embedding.embedding for embedding in embeddings if embedding.embedding is not None}
    ranked = [SearchHit(memory=memory, score=_cosine_similarity(query_vector, vectors[memory.id])) for memory in memories if memory.id in vectors]
    ranked.sort(key=lambda hit: (hit.score, hit.memory.created_at), reverse=True)
    return ranked[:limit]


def reciprocal_rank_fusion(rankings: list[list[SearchHit]], *, limit: int) -> list[SearchHit]:
    """Combine rankings without assuming lexical and cosine scores share a scale."""
    scores: dict[str, float] = {}
    memories: dict[str, Memory] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            memories[hit.memory.id] = hit.memory
            scores[hit.memory.id] = scores.get(hit.memory.id, 0.0) + 1.0 / (RRF_CONSTANT + rank)
    hits = [SearchHit(memory=memories[memory_id], score=score) for memory_id, score in scores.items()]
    hits.sort(key=lambda hit: (hit.score, hit.memory.created_at), reverse=True)
    return hits[:limit]
