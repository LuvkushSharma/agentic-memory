"""Privacy-conscious, optional Langfuse tracing helpers."""

import logging
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Iterator

logger = logging.getLogger("agentic_memory.observability")


def tracing_enabled() -> bool:
    return bool(
        os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    )


@lru_cache(maxsize=1)
def _get_langfuse_client() -> Any:
    from langfuse import get_client

    return get_client()


@contextmanager
def observation(
    name: str,
    *,
    as_type: str = "span",
    model: str | None = None,
    input_metadata: dict[str, object] | None = None,
    metadata: dict[str, object] | None = None,
) -> Iterator[Any | None]:
    """Create an observation when configured; tracing failures never fail a request."""
    if not tracing_enabled():
        yield None
        return

    try:
        context = _get_langfuse_client().start_as_current_observation(
            as_type=as_type,
            name=name,
            model=model,
            input=input_metadata,
            metadata=metadata,
        )
        span = context.__enter__()
    except Exception as exc:
        logger.warning("Could not start Langfuse observation (%s)", type(exc).__name__)
        yield None
        return

    try:
        yield span
    except Exception as exc:
        try:
            span.update(level="ERROR", status_message=type(exc).__name__)
        except Exception:
            pass
        raise
    finally:
        try:
            context.__exit__(*sys.exc_info())
        except Exception as exc:
            logger.warning("Could not finish Langfuse observation (%s)", type(exc).__name__)


def flush_traces() -> None:
    if not tracing_enabled():
        return
    try:
        _get_langfuse_client().flush()
    except Exception as exc:
        logger.warning("Could not flush Langfuse events (%s)", type(exc).__name__)
