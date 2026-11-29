from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from agentic_memory.database import get_db_session

router = APIRouter()


@router.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    """Report that the API process is running."""
    return {"status": "ok"}


@router.get("/ready", tags=["health"])
def readiness_check(
    session: Session = Depends(get_db_session),
) -> dict[str, str]:
    """Report readiness only when the configured database is reachable."""
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Storage is unavailable") from exc
    return {"status": "ready"}
