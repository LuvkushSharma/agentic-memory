from contextlib import asynccontextmanager
import hmac
import os
from time import perf_counter

from fastapi import FastAPI, Header, Request, HTTPException
from fastapi.responses import Response

from agentic_memory.api.routes.health import router as health_router
from agentic_memory.api.routes.episodes import router as episodes_router
from agentic_memory.api.routes.memories import router as memories_router
from agentic_memory.config import validate_hosted_storage_configuration
from agentic_memory.api.rate_limit import apply_rate_limit
from agentic_memory.memory.embeddings import close_embedding_provider
from agentic_memory.memory.vector_store import check_vector_store
from agentic_memory.metrics import HTTP_REQUESTS, HTTP_REQUEST_DURATION, render_metrics
from agentic_memory.observability import flush_traces, observation, tracing_enabled
from agentic_memory.persistence import get_repository

@asynccontextmanager
async def lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
    validate_hosted_storage_configuration()
    repository = get_repository()
    try:
        repository.check_connection()
        check_vector_store()
        yield
    finally:
        close_embedding_provider()
        flush_traces()
        close = getattr(repository, "close", None)
        if close is not None:
            close()


app = FastAPI(
    title="Agentic Memory Service",
    description="A reusable memory service for AI applications and agents.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(episodes_router)
app.include_router(memories_router)


@app.get("/metrics", include_in_schema=False)
async def metrics_endpoint(authorization: str | None = Header(default=None)) -> Response:
    """Expose metrics only to an operator holding the metrics bearer token."""
    expected = os.getenv("MEMORY_METRICS_TOKEN", "").strip()
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if len(expected) < 32:
        raise HTTPException(status_code=503, detail="Metrics authentication is not configured")
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Metrics authorization is required", headers={"WWW-Authenticate": "Bearer"})
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)


@app.middleware("http")
async def record_http_metrics(request: Request, call_next):  # type: ignore[no-untyped-def]
    if request.url.path == "/metrics":
        return await call_next(request)

    started = perf_counter()
    method = request.method
    status = "500"
    try:
        response = await apply_rate_limit(request)
        if response is None:
            response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        route = request.scope.get("route")
        route_name = getattr(route, "path", "unmatched")
        HTTP_REQUESTS.labels(method=method, route=route_name, status=status).inc()
        HTTP_REQUEST_DURATION.labels(method=method, route=route_name).observe(
            perf_counter() - started
        )


@app.middleware("http")
async def trace_api_request(request: Request, call_next):  # type: ignore[no-untyped-def]
    if not tracing_enabled() or request.url.path in {"/health", "/ready", "/metrics"}:
        return await call_next(request)

    with observation(
        "memory.api.request",
        input_metadata={"method": request.method},
    ) as span:
        response = await call_next(request)
        route = request.scope.get("route")
        if span is not None:
            span.update(
                output={"status_code": response.status_code},
                metadata={"route": getattr(route, "path", "unmatched")},
            )
        return response
