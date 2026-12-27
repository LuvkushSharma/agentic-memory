"""Poll durable extraction operations and turn episodes into memories."""

import logging
import hmac
import os
import random
import time
from datetime import datetime, timedelta, timezone
from threading import Thread
from uuid import uuid4
from wsgiref.simple_server import make_server

from agentic_memory.config import get_tenant_llm_settings, validate_hosted_storage_configuration
from agentic_memory.database import SessionFactory
from agentic_memory.memory.extraction import MemoryExtractor
from agentic_memory.memory.embeddings import EmbeddingProvider, close_embedding_provider, get_embedding_provider
from agentic_memory.memory.vector_store import (
    get_vector_store_provider,
    get_embedding_identity,
    check_vector_store,
    metadata_for_memory,
    upsert_documents,
)
from agentic_memory.models import Episode, Memory, MemoryEmbedding, Operation, TenantLLMProfile
from agentic_memory.observability import flush_traces, observation
from agentic_memory.metrics import (
    WORKER_OPERATIONS,
    WORKER_OPERATION_DURATION,
    WORKER_FAILED_OPERATIONS,
    WORKER_QUEUE_DEPTH,
)
from agentic_memory.persistence import PersistenceRepository, SQLAlchemyRepository, get_repository

logger = logging.getLogger("agentic_memory.worker")
POLL_INTERVAL_SECONDS = 1
LEASE_DURATION_SECONDS = 180
RETRY_BASE_SECONDS = 5
RETRY_MAX_SECONDS = 300
RETRYABLE_STATUS_CODES = {408, 409, 425, 429}
RETRYABLE_CONNECTION_ERRORS = {
    "APIConnectionError",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "Timeout",
}


def _repository() -> PersistenceRepository:
    if os.getenv("PERSISTENCE_PROVIDER", "sqlalchemy").strip().casefold() == "mongodb":
        return get_repository()
    return SQLAlchemyRepository(SessionFactory)


def _is_retryable(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int):
        return status_code in RETRYABLE_STATUS_CODES or status_code >= 500
    return isinstance(exc, (ConnectionError, TimeoutError)) or type(exc).__name__ in RETRYABLE_CONNECTION_ERRORS


def _retry_delay_seconds(attempt_count: int) -> float:
    delay = min(RETRY_MAX_SECONDS, RETRY_BASE_SECONDS * 2 ** max(0, attempt_count - 1))
    return delay + random.uniform(0, delay * 0.2)


def _claim_next_operation() -> str | None:
    """Atomically claim ready work or reclaim work whose worker lease expired."""
    now = datetime.now(timezone.utc)
    lease_expires_at = now + timedelta(seconds=LEASE_DURATION_SECONDS)
    return _repository().claim_operation(now, lease_expires_at)


def _process_operation(
    operation_id: str,
    extractor: MemoryExtractor,
    embedding_provider: EmbeddingProvider | None,
) -> None:
    repository = _repository()
    operation = repository.get(Operation, operation_id)
    episode = repository.get(Episode, operation.episode_id) if operation else None
    if operation is None or episode is None:
        raise ValueError("The extraction operation or source episode is missing")
    episode_snapshot = {
            "id": episode.id,
            "tenant_id": episode.tenant_id,
            "user_id": episode.user_id,
            "agent_id": episode.agent_id,
            "session_id": episode.session_id,
            "source": episode.source,
            "content": episode.content,
            "occurred_at": episode.occurred_at,
            "expires_at": episode.expires_at,
            "created_at": episode.created_at,
            "attributes": episode.attributes,
    }

    # The provider request happens outside a DB transaction so slow model calls
    # do not keep database locks open.
    episode_copy = Episode(**episode_snapshot)
    candidates = extractor.extract(episode_copy)
    selected_types = episode_copy.attributes.get("memory_types")
    if isinstance(selected_types, list):
        allowed_types = {kind for kind in selected_types if kind in {"episodic", "semantic", "procedural"}}
        candidates = [candidate for candidate in candidates if candidate.memory_type in allowed_types]
    pinecone = get_vector_store_provider() == "pinecone"
    if pinecone:
        model, dimensions = get_embedding_identity()
        vectors = [None] * len(candidates)
    else:
        assert embedding_provider is not None
        model, dimensions = embedding_provider.model, embedding_provider.dimensions
        vectors = embedding_provider.embed_documents([candidate.content for candidate in candidates])
        if len(vectors) != len(candidates):
            raise ValueError("Embedding provider returned an unexpected result count")
    seen: set[tuple[str, str]] = set()
    memories: list[Memory] = []
    memory_vectors: list[list[float] | None] = []
    for candidate, vector in zip(candidates, vectors, strict=True):
        identity = (candidate.memory_type, candidate.content.casefold())
        if identity in seen:
            continue
        seen.add(identity)
        memory_vectors.append(vector)
        memories.append(
            Memory(
                id=str(uuid4()),
                tenant_id=episode_copy.tenant_id,
                user_id=episode_copy.user_id,
                agent_id=episode_copy.agent_id,
                session_id=episode_copy.session_id,
                episode_id=episode_copy.id,
                memory_type=candidate.memory_type,
                content=candidate.content,
                confidence=candidate.confidence,
                attributes={"extraction_operation_id": operation_id},
            )
        )

    if pinecone and memories:
        upsert_documents(
            tenant_id=episode_copy.tenant_id,
            records=[
                {"id": memory.id, "content": memory.content, "metadata": metadata_for_memory(memory, model)}
                for memory in memories
            ],
        )

    embeddings = [MemoryEmbedding(memory_id=memory.id, tenant_id=memory.tenant_id, model=model, dimensions=dimensions, embedding=vector) for memory, vector in zip(memories, memory_vectors, strict=True)]
    repository.complete_operation(operation_id, memories, embeddings, datetime.now(timezone.utc))


def refresh_queue_metrics() -> None:
    """Refresh low-cardinality queue gauges; never attach tenant identifiers."""
    for status in ("pending", "running"):
        WORKER_QUEUE_DEPTH.labels(status=status).set(0)
    WORKER_FAILED_OPERATIONS.set(0)
    try:
        repository = _repository()
        for status in ("pending", "running"):
            WORKER_QUEUE_DEPTH.labels(status=status).set(repository.count(Operation, {"status": status}))
        WORKER_FAILED_OPERATIONS.set(repository.count(Operation, {"status": "failed"}))
    except Exception as exc:
        logger.warning("Unable to refresh worker queue metrics (%s)", type(exc).__name__)


def process_one_operation(
    extractor: MemoryExtractor | None, embedding_provider: EmbeddingProvider | None
) -> bool:
    operation_id = _claim_next_operation()
    if operation_id is None:
        refresh_queue_metrics()
        return False
    started = time.perf_counter()
    outcome = "failed"
    selected_extractor = extractor
    owns_extractor = False
    try:
        repository = _repository()
        operation = repository.get(Operation, operation_id)
        episode = repository.get(Episode, operation.episode_id) if operation else None
        if operation is None or episode is None:
            raise ValueError("The extraction operation or source episode is missing")
        tenant_id = episode.tenant_id
        profile_exists = repository.get(TenantLLMProfile, tenant_id) is not None
        if profile_exists or selected_extractor is None:
            from agentic_memory.memory.extraction import create_memory_extractor
            settings = get_tenant_llm_settings(repository, tenant_id)
            selected_extractor = create_memory_extractor(settings)
            owns_extractor = True
        assert selected_extractor is not None
        with observation(
            "memory.worker.operation",
            input_metadata={"operation_id": operation_id},
        ) as span:
            _process_operation(operation_id, selected_extractor, embedding_provider)
            outcome = "succeeded"
            if span is not None:
                span.update(output={"status": "succeeded"})
    except Exception as exc:
        # Provider exception messages can contain request details, so keep the
        # durable error safe and log only the exception class and operation ID.
        logger.error(
            "Extraction failed for operation %s (%s)", operation_id, type(exc).__name__
        )
        now = datetime.now(timezone.utc)
        repository = _repository()
        operation = repository.get(Operation, operation_id)
        if operation is not None and operation.status == "running":
            can_retry = _is_retryable(exc) and operation.attempt_count < operation.max_attempts
            outcome = "retrying" if can_retry else "failed"
            next_attempt_at = now + timedelta(seconds=_retry_delay_seconds(operation.attempt_count)) if can_retry else None
            repository.update_one(Operation, {"id": operation_id, "status": "running"}, {"status": "pending" if can_retry else "failed", "finished_at": None if can_retry else now, "lease_expires_at": None, "next_attempt_at": next_attempt_at, "error_summary": "Temporary extraction failure; retry scheduled." if can_retry else "Extraction failed after retries. Check the configured provider, model, and API key."})
    finally:
        WORKER_OPERATIONS.labels(outcome=outcome).inc()
        WORKER_OPERATION_DURATION.observe(time.perf_counter() - started)
        refresh_queue_metrics()
        if owns_extractor and selected_extractor is not None:
            selected_extractor.close()
    return True


def run_worker() -> None:
    logging.basicConfig(level=logging.INFO)
    validate_hosted_storage_configuration()
    repository = _repository()
    repository.check_connection()
    check_vector_store()
    from prometheus_client import make_wsgi_app

    metrics_port = int(os.getenv("MEMORY_WORKER_METRICS_PORT", "8003"))
    metrics_host = os.getenv("MEMORY_WORKER_METRICS_HOST", "127.0.0.1")
    metrics_token = os.getenv("MEMORY_WORKER_METRICS_TOKEN", "").strip()
    metrics_app = make_wsgi_app()

    def protected_metrics(environ, start_response):  # type: ignore[no-untyped-def]
        authorization = environ.get("HTTP_AUTHORIZATION", "")
        if len(metrics_token) < 32:
            start_response("503 Service Unavailable", [("Content-Type", "text/plain")])
            return [b"Worker metrics authentication is not configured"]
        if not hmac.compare_digest(authorization, f"Bearer {metrics_token}"):
            start_response("401 Unauthorized", [("Content-Type", "text/plain"), ("WWW-Authenticate", "Bearer")])
            return [b"Worker metrics authorization is required"]
        return metrics_app(environ, start_response)

    metrics_server = make_server(metrics_host, metrics_port, protected_metrics)
    Thread(target=metrics_server.serve_forever, name="protected-worker-metrics", daemon=True).start()
    embedding_provider = None if get_vector_store_provider() == "pinecone" else get_embedding_provider()
    logger.info("Memory extraction worker started")
    try:
        while True:
            if not process_one_operation(None, embedding_provider):
                time.sleep(POLL_INTERVAL_SECONDS)
    finally:
        if embedding_provider is not None:
            close_embedding_provider()
        flush_traces()
        close = getattr(repository, "close", None)
        if close is not None:
            close()


if __name__ == "__main__":
    run_worker()
