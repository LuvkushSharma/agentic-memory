from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from agentic_memory.api.routes.health import router as health_router
from agentic_memory.api.routes.episodes import router as episodes_router
from agentic_memory.api.routes.memories import router as memories_router
from agentic_memory.memory.embeddings import close_embedding_provider
from agentic_memory.observability import flush_traces, observation, tracing_enabled

@asynccontextmanager
async def lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
    try:
        yield
    finally:
        close_embedding_provider()
        flush_traces()


app = FastAPI(
    title="Agentic Memory Service",
    description="A reusable memory service for AI applications and agents.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(episodes_router)
app.include_router(memories_router)


@app.middleware("http")
async def trace_api_request(request: Request, call_next):  # type: ignore[no-untyped-def]
    if not tracing_enabled() or request.url.path in {"/health", "/ready"}:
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
