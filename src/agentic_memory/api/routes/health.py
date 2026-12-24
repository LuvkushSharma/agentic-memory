from fastapi import APIRouter, Depends, HTTPException

from agentic_memory.metrics import API_READY
from agentic_memory.memory.vector_store import check_vector_store
from agentic_memory.persistence import PersistenceRepository, get_repository

router = APIRouter()


@router.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    """Report that the API process is running."""
    return {"status": "ok"}


@router.get("/ready", tags=["health"])
def readiness_check(
    repository: PersistenceRepository = Depends(get_repository),
) -> dict[str, str]:
    """Report readiness only when the configured database is reachable."""
    try:
        repository.check_connection()
        check_vector_store()
    except Exception as exc:
        API_READY.set(0)
        raise HTTPException(status_code=503, detail="Storage is unavailable") from exc
    API_READY.set(1)
    return {"status": "ready"}
