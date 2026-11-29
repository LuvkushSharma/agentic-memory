from fastapi import FastAPI

from agentic_memory.api.routes.health import router as health_router

app = FastAPI(
    title="Agentic Memory Service",
    description="A reusable memory service for AI applications and agents.",
    version="0.1.0",
)

app.include_router(health_router)
