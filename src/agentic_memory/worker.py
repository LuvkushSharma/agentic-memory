"""Poll durable extraction operations and turn episodes into memories."""

import logging
import time
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from agentic_memory.database import SessionFactory
from agentic_memory.memory.extraction import MemoryExtractor, create_memory_extractor
from agentic_memory.models import Episode, Memory, Operation

logger = logging.getLogger("agentic_memory.worker")
POLL_INTERVAL_SECONDS = 1


def _claim_next_operation() -> str | None:
    """Atomically change one pending operation to running."""
    with SessionFactory() as session:
        operation_id = session.scalar(
            select(Operation.id)
            .where(Operation.status == "pending")
            .order_by(Operation.created_at)
            .limit(1)
        )
        if operation_id is None:
            return None

        result = session.execute(
            update(Operation)
            .where(Operation.id == operation_id, Operation.status == "pending")
            .values(status="running")
        )
        session.commit()
        return operation_id if result.rowcount == 1 else None


def _process_operation(operation_id: str, extractor: MemoryExtractor) -> None:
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
    seen: set[tuple[str, str]] = set()
    memories: list[Memory] = []
    for candidate in candidates:
        identity = (candidate.memory_type, candidate.content.casefold())
        if identity in seen:
            continue
        seen.add(identity)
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
        operation.status = "succeeded"
        operation.finished_at = datetime.now(timezone.utc)
        operation.error_summary = None


def process_one_operation(extractor: MemoryExtractor) -> bool:
    operation_id = _claim_next_operation()
    if operation_id is None:
        return False
    try:
        _process_operation(operation_id, extractor)
    except Exception as exc:
        # Provider exception messages can contain request details, so keep the
        # durable error safe and log only the exception class and operation ID.
        logger.error(
            "Extraction failed for operation %s (%s)", operation_id, type(exc).__name__
        )
        with SessionFactory.begin() as session:
            operation = session.get(Operation, operation_id)
            if operation is not None and operation.status == "running":
                operation.status = "failed"
                operation.finished_at = datetime.now(timezone.utc)
                operation.error_summary = (
                    "Extraction failed. Check the configured provider, model, and API key."
                )
    return True


def run_worker() -> None:
    logging.basicConfig(level=logging.INFO)
    extractor = create_memory_extractor()
    logger.info("Memory extraction worker started")
    try:
        while True:
            if not process_one_operation(extractor):
                time.sleep(POLL_INTERVAL_SECONDS)
    finally:
        extractor.close()


if __name__ == "__main__":
    run_worker()
