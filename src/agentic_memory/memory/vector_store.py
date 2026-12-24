"""Vector persistence adapters for local development and Pinecone deployments."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx


@dataclass(frozen=True)
class PineconeSettings:
    api_key: str
    index_host: str


def get_vector_store_provider() -> str:
    provider = os.getenv("MEMORY_VECTOR_STORE", "local").strip().lower()
    if provider not in {"local", "pinecone"}:
        raise ValueError("MEMORY_VECTOR_STORE must be 'local' or 'pinecone'")
    return provider


def get_pinecone_settings() -> PineconeSettings:
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    index_host = os.getenv("PINECONE_INDEX_HOST", "").strip().rstrip("/")
    if not api_key:
        raise ValueError("PINECONE_API_KEY is required when MEMORY_VECTOR_STORE=pinecone")
    if not index_host.startswith("https://") or any(c in index_host for c in "?#"):
        raise ValueError("PINECONE_INDEX_HOST must be the HTTPS host URL for a Pinecone index")
    return PineconeSettings(api_key=api_key, index_host=index_host)


def _namespace(tenant_id: str) -> str:
    # A stable, bounded namespace avoids passing tenant-controlled text as a
    # provider namespace while keeping Pinecone's per-tenant isolation.
    return "tenant-" + hashlib.sha256(tenant_id.encode()).hexdigest()[:40]


def _client() -> httpx.Client:
    settings = get_pinecone_settings()
    return httpx.Client(
        base_url=settings.index_host,
        headers={
            "Api-Key": settings.api_key,
            "Content-Type": "application/json",
            "X-Pinecone-Api-Version": "2026-10",
        },
        timeout=httpx.Timeout(15.0, connect=5.0),
        follow_redirects=False,
    )


def check_vector_store() -> None:
    """Fail readiness when Pinecone cannot answer a lightweight stats request."""
    if get_vector_store_provider() == "local":
        return
    with _client() as client:
        response = client.post("/describe_index_stats", json={})
        response.raise_for_status()


def upsert_vectors(
    *, tenant_id: str, records: list[dict[str, Any]], vectors: list[list[float]]
) -> None:
    """Store memory vectors with tenant-owned namespace and filter metadata."""
    if get_vector_store_provider() != "pinecone" or not records:
        return
    if len(records) != len(vectors):
        raise ValueError("Vector and metadata counts do not match")
    payload = {
        "namespace": _namespace(tenant_id),
        "vectors": [
            {"id": record["id"], "values": vector, "metadata": record["metadata"]}
            for record, vector in zip(records, vectors, strict=True)
        ],
    }
    with _client() as client:
        response = client.post("/vectors/upsert", json=payload)
        response.raise_for_status()


def delete_vectors(*, tenant_id: str, memory_ids: list[str]) -> None:
    if get_vector_store_provider() != "pinecone" or not memory_ids:
        return
    with _client() as client:
        response = client.post(
            "/vectors/delete",
            json={"namespace": _namespace(tenant_id), "ids": memory_ids},
        )
        response.raise_for_status()


def query_vectors(
    *,
    tenant_id: str,
    vector: list[float],
    model: str,
    scope: Any,
    memory_types: list[str] | None,
    limit: int,
) -> list[tuple[str, float]]:
    """Return Pinecone IDs/scores; SQL remains authoritative for memory data."""
    if get_vector_store_provider() != "pinecone":
        return []
    now = datetime.now(timezone.utc).timestamp()
    filters: dict[str, Any] = {"model": {"$eq": model}, "status": {"$eq": "active"}}
    for field in ("user_id", "agent_id", "session_id"):
        value = getattr(scope, field)
        if value is not None:
            filters[field] = {"$eq": value}
    if memory_types:
        filters["memory_type"] = {"$in": memory_types}
    filters["$or"] = [
        {"valid_from": {"$exists": False}},
        {"valid_from": {"$lte": now}},
    ]
    filters["$and"] = [{
        "$or": [{"valid_until": {"$exists": False}}, {"valid_until": {"$gt": now}}]
    }]
    with _client() as client:
        response = client.post(
            "/query",
            json={
                "namespace": _namespace(tenant_id),
                "vector": vector,
                "topK": limit,
                "includeMetadata": False,
                "filter": filters,
            },
        )
        response.raise_for_status()
        matches = response.json().get("matches", [])
    return [(str(match["id"]), float(match["score"])) for match in matches]


def metadata_for_memory(memory: Any, model: str) -> dict[str, Any]:
    """Build Pinecone-filterable metadata without duplicating memory content."""
    metadata: dict[str, Any] = {
        "model": model,
        "status": memory.status,
        "memory_type": memory.memory_type,
    }
    for field in ("user_id", "agent_id", "session_id"):
        value = getattr(memory, field)
        if value is not None:
            metadata[field] = value
    if memory.valid_from is not None:
        value = memory.valid_from
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        metadata["valid_from"] = value.timestamp()
    if memory.valid_until is not None:
        value = memory.valid_until
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        metadata["valid_until"] = value.timestamp()
    return metadata
