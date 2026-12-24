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

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.orm import Session

from agentic_memory.config import get_tenant_llm_settings
from agentic_memory.database import SessionFactory
from agentic_memory.memory.extraction import MemoryExtractor
from agentic_memory.memory.embeddings import EmbeddingProvider, close_embedding_provider, get_embedding_provider
from agentic_memory.memory.vector_store import (
    get_vector_store_provider,
    metadata_for_memory,
    upsert_vectors,
)
from agentic_memory.models import Episode, Memory, MemoryEmbedding, Operation, TenantLLMProfile
from agentic_memory.observability import flush_traces, observation
from agentic_memory.metrics import (
    WORKER_OPERATIONS,
    WORKER_OPERATION_DURATION,
    WORKER_FAILED_OPERATIONS,
    WORKER_QUEUE_DEPTH,
)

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
    pinecone = get_vector_store_provider() == "pinecone"
    if pinecone:
        upsert_vectors(
            tenant_id=episode_copy.tenant_id,
            records=[
                {"id": memory.id, "metadata": metadata_for_memory(memory, embedding_provider.model)}
                for memory in memories
            ],
            vectors=memory_vectors,
        )

    with SessionFactory.begin() as session:
        # A worker can die repeatedly without reaching the normal exception
        # handler. Stop reclaiming once those crashed attempts use the budget.
        session.execute(
            update(Operation)
            .where(
                Operation.status == "running",
                Operation.lease_expires_at.is_not(None),
                Operation.lease_expires_at <= now,
                Operation.attempt_count >= Operation.max_attempts,
            )
            .values(
                status="failed",
                finished_at=now,
                lease_expires_at=None,
                next_attempt_at=None,
                error_summary="Worker lease expired after the maximum attempts.",
            )
        )
    pending_ready = and_(
        Operation.status == "pending",
        or_(Operation.next_attempt_at.is_(None), Operation.next_attempt_at <= now),
    )
    lease_expired = and_(
        Operation.status == "running",
        Operation.lease_expires_at.is_not(None),
        Operation.lease_expires_at <= now,
        Operation.attempt_count < Operation.max_attempts,
    )
    claimable = or_(pending_ready, lease_expired)
    with SessionFactory() as session:
        operation_id = session.scalar(
            select(Operation.id)
            .where(claimable)
            .order_by(Operation.created_at)
            .limit(1)
        )
        if operation_id is None:
            return None

        result = session.execute(
            update(Operation)
            .where(Operation.id == operation_id, claimable)
            .values(
                status="running",
                attempt_count=Operation.attempt_count + 1,
                lease_expires_at=lease_expires_at,
                finished_at=None,
                error_summary=None,
            )
        )
        session.commit()
        return operation_id if result.rowcount == 1 else None


def _process_operation(
    operation_id: str,
    extractor: MemoryExtractor,
    embedding_provider: EmbeddingProvider,
) -> None:
    with SessionFactory() as session:
        operation = session.get(Operation, operation_id)
        episode = session.get(Episode, operation.episode_id) if operation else None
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
    vectors = embedding_provider.embed_documents([candidate.content for candidate in candidates])
    if len(vectors) != len(candidates):
        raise ValueError("Embedding provider returned an unexpected result count")
    seen: set[tuple[str, str]] = set()
    memories: list[Memory] = []
    memory_vectors: list[list[float]] = []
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

    with SessionFactory.begin() as session:
        operation = session.get(Operation, operation_id)
        if operation is None or operation.status != "running":
            return
        session.add_all(memories)
        session.add_all(
            [
                MemoryEmbedding(
                    memory_id=memory.id,
                    tenant_id=memory.tenant_id,
                    model=embedding_provider.model,
                    dimensions=embedding_provider.dimensions,
                    embedding=None if pinecone else vector,
                )
                for memory, vector in zip(memories, memory_vectors, strict=True)
            ]
        )
        operation.status = "succeeded"
        operation.finished_at = datetime.now(timezone.utc)
        operation.error_summary = None
        operation.next_attempt_at = None
        operation.lease_expires_at = None


def refresh_queue_metrics() -> None:
    """Refresh low-cardinality queue gauges; never attach tenant identifiers."""
    for status in ("pending", "running"):
        WORKER_QUEUE_DEPTH.labels(status=status).set(0)
    WORKER_FAILED_OPERATIONS.set(0)
    try:
        with SessionFactory() as session:
            rows = session.execute(
                select(Operation.status, func.count())
                .group_by(Operation.status)
            ).all()
        for status, count in rows:
            if status in {"pending", "running"}:
                WORKER_QUEUE_DEPTH.labels(status=status).set(count)
            elif status == "failed":
                WORKER_FAILED_OPERATIONS.set(count)
    except Exception as exc:
        logger.warning("Unable to refresh worker queue metrics (%s)", type(exc).__name__)


def process_one_operation(
    extractor: MemoryExtractor | None, embedding_provider: EmbeddingProvider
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
        with SessionFactory() as session:
            operation = session.get(Operation, operation_id)
            episode = session.get(Episode, operation.episode_id) if operation else None
            if operation is None or episode is None:
                raise ValueError("The extraction operation or source episode is missing")
            tenant_id = episode.tenant_id
            profile_exists = session.get(TenantLLMProfile, tenant_id) is not None
            if profile_exists or selected_extractor is None:
                from agentic_memory.memory.extraction import create_memory_extractor

                settings = get_tenant_llm_settings(session, tenant_id)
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
        with SessionFactory.begin() as session:
            operation = session.get(Operation, operation_id)
            if operation is not None and operation.status == "running":
                can_retry = _is_retryable(exc) and operation.attempt_count < operation.max_attempts
                outcome = "retrying" if can_retry else "failed"
                operation.status = "pending" if can_retry else "failed"
                operation.finished_at = None if can_retry else now
                operation.lease_expires_at = None
                if can_retry:
                    operation.next_attempt_at = now + timedelta(
                        seconds=_retry_delay_seconds(operation.attempt_count)
                    )
                    operation.error_summary = "Temporary extraction failure; retry scheduled."
                else:
                    operation.next_attempt_at = None
                    operation.error_summary = (
                        "Extraction failed after retries. Check the configured provider, model, and API key."
                    )
    finally:
        WORKER_OPERATIONS.labels(outcome=outcome).inc()
        WORKER_OPERATION_DURATION.observe(time.perf_counter() - started)
        refresh_queue_metrics()
        if owns_extractor and selected_extractor is not None:
            selected_extractor.close()
    return True


def run_worker() -> None:
    logging.basicConfig(level=logging.INFO)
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
    embedding_provider = get_embedding_provider()
    logger.info("Memory extraction worker started")
    try:
        while True:
            if not process_one_operation(None, embedding_provider):
                time.sleep(POLL_INTERVAL_SECONDS)
    finally:
        close_embedding_provider()
        flush_traces()


if __name__ == "__main__":
    run_worker()
