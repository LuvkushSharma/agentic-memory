"""Small per-process sliding-window limit for local/single-process deployments.

For multiple API replicas, enforce limits at a shared gateway or use a shared
counter store. This process-local limiter is defense in depth, not distributed
quota enforcement.
"""

import asyncio
import hashlib
import os
import time
from collections import deque

from fastapi import Request
from fastapi.responses import JSONResponse

_WINDOW_SECONDS = 60.0
_requests: dict[str, deque[float]] = {}
_lock = asyncio.Lock()


def _limit_per_minute() -> int:
    value = int(os.getenv("MEMORY_RATE_LIMIT_PER_MINUTE", "120"))
    if value < 1:
        raise ValueError("MEMORY_RATE_LIMIT_PER_MINUTE must be at least 1")
    return value


async def apply_rate_limit(request: Request) -> JSONResponse | None:
    """Limit each credential and source IP independently on data API routes."""
    if not request.url.path.startswith("/v1/"):
        return None
    now = time.monotonic()
    credentials = request.headers.get("authorization", "")
    credential_id = hashlib.sha256(credentials.encode("utf-8")).hexdigest()
    source_ip = request.client.host if request.client else "unknown"
    keys = (f"credential:{credential_id}", f"ip:{source_ip}")
    limit = _limit_per_minute()
    async with _lock:
        deques = [_requests.setdefault(key, deque()) for key in keys]
        for values in deques:
            while values and values[0] <= now - _WINDOW_SECONDS:
                values.popleft()
        if any(len(values) >= limit for values in deques):
            oldest = min(values[0] for values in deques if len(values) >= limit)
            retry_after = max(1, int(_WINDOW_SECONDS - (now - oldest)))
            return JSONResponse(
                status_code=429,
                content={"detail": "Request rate limit exceeded"},
                headers={"Retry-After": str(retry_after)},
            )
        for values in deques:
            values.append(now)
        if len(_requests) > 10_000:
            stale_before = now - _WINDOW_SECONDS
            for key in list(_requests):
                values = _requests[key]
                while values and values[0] <= stale_before:
                    values.popleft()
                if not values:
                    del _requests[key]
    return None


def reset_rate_limits() -> None:
    """Clear process state; intended for isolated tests and local shutdown hooks."""
    _requests.clear()
